"""Compose script+image frames and stitch MP4 with ffmpeg (no LLM)."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance, ImageFont


def _resolve_ffmpeg() -> str | None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        return exe if exe and Path(exe).is_file() else None
    except Exception:
        return None


def _needs_complex_shaping(text: str) -> bool:
    """Return True when text contains scripts requiring HarfBuzz/libass shaping."""
    return any(0x0600 <= ord(ch) <= 0x0EFF for ch in text)


def _font(
    size: int = 22,
    text: str = "",
    *,
    bold: bool = False,
    italic: bool = False,
) -> ImageFont.ImageFont:
    needs_indic = _needs_complex_shaping(text)
    candidates: list[Path] = []
    if needs_indic:
        candidates.extend(
            [
                Path(r"C:\Windows\Fonts\Nirmala.ttc"),
                Path(r"C:\Windows\Fonts\seguisym.ttf"),
                Path("/System/Library/Fonts/Supplemental/KohinoorTelugu.ttc"),
            ]
        )
    if bold and italic:
        candidates.extend(
            [
                Path(r"C:\Windows\Fonts\segoeuiz.ttf"),
                Path(r"C:\Windows\Fonts\arialbi.ttf"),
            ]
        )
    elif bold:
        candidates.extend(
            [
                Path(r"C:\Windows\Fonts\segoeuib.ttf"),
                Path(r"C:\Windows\Fonts\arialbd.ttf"),
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
                Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
            ]
        )
    elif italic:
        candidates.extend(
            [
                Path(r"C:\Windows\Fonts\segoeuii.ttf"),
                Path(r"C:\Windows\Fonts\ariali.ttf"),
                Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
                Path("/System/Library/Fonts/Supplemental/Arial Italic.ttf"),
            ]
        )
    candidates.extend(
        [
            Path(r"C:\Windows\Fonts\segoeui.ttf"),
            Path(r"C:\Windows\Fonts\arial.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
            Path(__file__).resolve().parents[1] / "writing" / "fonts" / "CourierPrime-Regular.ttf",
            Path("/System/Library/Fonts/Supplemental/Courier New.ttf"),
        ]
    )
    for p in candidates:
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> float:
    try:
        return float(draw.textlength(text, font=font))
    except Exception:
        bbox = draw.textbbox((0, 0), text, font=font)
        return float(bbox[2] - bbox[0])


def _wrap_measured(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: float,
    first_line_width: float | None = None,
) -> list[str]:
    """Word-wrap text using actual rendered glyph width."""
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = ""
    limit = first_line_width if first_line_width is not None else max_width
    for word in words:
        candidate = word if not cur else f"{cur} {word}"
        if _text_width(draw, candidate, font) <= limit or not cur:
            cur = candidate
        else:
            lines.append(cur)
            cur = word
            limit = max_width
    if cur:
        lines.append(cur)
    return lines


def _truncate_measured(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont,
    max_width: float,
) -> str:
    clean = " ".join(str(text).split())
    if _text_width(draw, clean, font) <= max_width:
        return clean
    ell = "…"
    words = clean.split()
    while len(words) > 1:
        words.pop()
        cand = " ".join(words).rstrip(" ,;:-") + ell
        if _text_width(draw, cand, font) <= max_width:
            return cand
    while len(clean) > 1 and _text_width(draw, clean + ell, font) > max_width:
        clean = clean[:-1]
    return clean.rstrip() + ell


TIME_OF_DAY_GRADES: dict[str, dict[str, Any]] = {
    "s1_early": {"id": "s1_early", "brightness": 1.03, "contrast": 0.99, "saturation": 0.98, "rgb_gain": [0.99, 1.00, 1.03]},
    "s1_mid": {"id": "s1_mid", "brightness": 1.00, "contrast": 1.02, "saturation": 1.02, "rgb_gain": [1.02, 1.00, 0.98]},
    "s1_late": {"id": "s1_late", "brightness": 0.94, "contrast": 1.05, "saturation": 1.03, "rgb_gain": [1.03, 0.99, 0.95]},
    "s2_early": {"id": "s2_early", "brightness": 0.98, "contrast": 1.03, "saturation": 1.00, "rgb_gain": [0.96, 0.99, 1.05]},
    "s2_mid": {"id": "s2_mid", "brightness": 0.92, "contrast": 1.06, "saturation": 1.02, "rgb_gain": [0.94, 0.98, 1.07]},
    "s2_finale": {"id": "s2_finale", "brightness": 0.90, "contrast": 1.08, "saturation": 1.06, "rgb_gain": [1.04, 1.00, 0.96]},
}


def apply_lut(im: Image.Image, lut: dict[str, Any] | None) -> Image.Image:
    """Apply a playbook LUT (RGB gain/lift + contrast/sat/brightness). No LLM."""
    if not lut or lut.get("id") in (None, "none"):
        return im
    out = im.convert("RGB")
    contrast = float(lut.get("contrast") or 1.0)
    saturation = float(lut.get("saturation") or 1.0)
    brightness = float(lut.get("brightness") or 1.0)
    if abs(brightness - 1.0) > 1e-3:
        out = ImageEnhance.Brightness(out).enhance(brightness)
    if abs(contrast - 1.0) > 1e-3:
        out = ImageEnhance.Contrast(out).enhance(contrast)
    if abs(saturation - 1.0) > 1e-3:
        out = ImageEnhance.Color(out).enhance(saturation)

    gain = list(lut.get("rgb_gain") or [1.0, 1.0, 1.0])
    lift = list(lut.get("rgb_lift") or [0, 0, 0])
    warmth = float(lut.get("warmth") or 0.0)
    if warmth:
        gain[0] = float(gain[0]) * (1.0 + warmth * 0.35)
        gain[2] = float(gain[2]) * (1.0 - warmth * 0.35)

    if gain == [1.0, 1.0, 1.0] and lift == [0, 0, 0]:
        return out

    bands = out.split()
    adjusted = []
    for i, band in enumerate(bands):
        g = float(gain[i] if i < len(gain) else 1.0)
        lf = float(lift[i] if i < len(lift) else 0.0)
        if abs(g - 1.0) < 1e-6 and abs(lf) < 1e-6:
            adjusted.append(band)
            continue
        lut_table = [max(0, min(255, int(round(v * g + lf)))) for v in range(256)]
        adjusted.append(band.point(lut_table))
    return Image.merge("RGB", adjusted)


def _escape_ass_text(text: str) -> str:
    """Escape ASS override control characters in plain caption text."""
    return (
        text.replace("\\", "\\\u200b")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\r\n", r"\N")
        .replace("\r", r"\N")
        .replace("\n", r"\N")
    )


def _burn_caption_with_libass(
    bg_path: Path,
    script_lines: list[str],
    out_path: Path,
    *,
    width: int,
    height: int,
    image_height: int,
    action_text: str = "",
    dialogue_turns: list[tuple[str, str]] | None = None,
) -> bool:
    """Burn complex-script captions onto bg_path using ffmpeg's libass filter."""
    ffmpeg = _resolve_ffmpeg()
    if not ffmpeg:
        return False

    clean_action = " ".join(str(action_text or "").split())
    clean_turns = [
        (str(spk).strip(), str(txt).strip())
        for spk, txt in (dialogue_turns or [])
        if str(txt).strip()
    ]
    cleaned = [str(line).strip() for line in script_lines if str(line).strip()]
    if not clean_turns and not clean_action and not cleaned:
        return False

    if clean_turns or clean_action:
        ass_parts: list[str] = []
        if clean_action:
            escaped_action = _escape_ass_text(clean_action)
            if clean_turns:
                ass_parts.append(rf"{{\c&HC2AA9A&\i1}}{escaped_action}{{\r}}")
            else:
                ass_parts.append(escaped_action)
        for spk, txt in clean_turns:
            escaped_txt = _escape_ass_text(txt)
            if spk:
                escaped_spk = _escape_ass_text(spk)
                ass_parts.append(rf"{{\c&H7BCFF0&\b1}}{escaped_spk}:{{\r}} {escaped_txt}")
            else:
                ass_parts.append(escaped_txt)
        ass_text = r"\N".join(ass_parts)
    elif len(cleaned) >= 2 and len(cleaned[0]) <= 40:
        speaker = _escape_ass_text(cleaned[0])
        body = r"\N".join(_escape_ass_text(line) for line in cleaned[1:])
        ass_text = rf"{{\c&H7BCFF0&\b1}}{speaker}{{\r}}\N{body}"
    else:
        ass_text = r"\N".join(_escape_ass_text(line) for line in cleaned)

    ass_content = "\n".join(
        [
            "[Script Info]",
            "ScriptType: v4.00+",
            f"PlayResX: {width}",
            f"PlayResY: {height}",
            "WrapStyle: 0",
            "ScaledBorderAndShadow: yes",
            "",
            "[V4+ Styles]",
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
            f"Style: Caption,Nirmala UI,28,&H00EEE8E6,&H00EEE8E6,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,48,48,{image_height + 26},1",
            "",
            "[Events]",
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
            f"Dialogue: 0,0:00:00.00,0:00:10.00,Caption,,0,0,0,,{ass_text}",
            "",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_abs = str(out_path.resolve())
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tmp_bg = tmp_dir / "bg.jpg"
            shutil.copy2(bg_path, tmp_bg)
            ass_file = tmp_dir / "caption.ass"
            ass_file.write_text(ass_content, encoding="utf-8")
            cmd = [
                ffmpeg,
                "-y",
                "-i",
                "bg.jpg",
                "-vf",
                "ass=caption.ass",
                "-frames:v",
                "1",
                "-q:v",
                "2",
                out_abs,
            ]
            r = subprocess.run(cmd, cwd=tmp_dir, capture_output=True, text=True, timeout=60)
            return r.returncode == 0 and out_path.is_file()
    except (OSError, subprocess.SubprocessError):
        return False


def compose_title_card(
    title: str,
    subtitle: str,
    detail: str,
    out_path: Path,
    *,
    width: int = 1280,
    height: int = 720,
    eyebrow: str = "",
) -> Path:
    """Render a clean cinematic slate card (title, scene slug, or end card)."""
    canvas = Image.new("RGB", (width, height), (12, 15, 21))
    draw = ImageDraw.Draw(canvas)

    # Subtle inset frame border
    draw.rectangle([40, 40, width - 40, height - 40], outline=(38, 44, 54), width=1)
    # Warm amber accent bar
    accent_y = height // 2 - 96
    draw.rectangle([width // 2 - 48, accent_y, width // 2 + 48, accent_y + 3], fill=(232, 184, 90))

    y = accent_y + 22
    if eyebrow.strip():
        ey_font = _font(15, eyebrow, bold=True)
        ey_text = eyebrow.strip().upper()
        ew = _text_width(draw, ey_text, ey_font)
        draw.text(((width - ew) / 2, y - 48), ey_text, fill=(232, 184, 90), font=ey_font)

    title_clean = title.strip()
    t_size = 54
    while t_size > 28:
        t_font = _font(t_size, title_clean, bold=True)
        if _text_width(draw, title_clean, t_font) <= width - 160:
            break
        t_size -= 4
    t_lines = _wrap_measured(draw, title_clean, t_font, width - 160)
    for line in t_lines[:2]:
        lw = _text_width(draw, line, t_font)
        draw.text(((width - lw) / 2, y), line, fill=(246, 248, 252), font=t_font)
        y += int(t_size * 1.2)

    if subtitle.strip():
        y += 14
        sub_font = _font(24, subtitle)
        for line in _wrap_measured(draw, subtitle.strip(), sub_font, width - 220)[:2]:
            lw = _text_width(draw, line, sub_font)
            draw.text(((width - lw) / 2, y), line, fill=(208, 216, 230), font=sub_font)
            y += 34

    if detail.strip():
        y += 18
        d_font = _font(17, detail, italic=True)
        for line in _wrap_measured(draw, detail.strip(), d_font, width - 260)[:2]:
            lw = _text_width(draw, line, d_font)
            draw.text(((width - lw) / 2, y), line, fill=(138, 152, 174), font=d_font)
            y += 26

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92)
    return out_path


def _draw_pill(
    canvas: Image.Image,
    text: str,
    x: int,
    y: int,
    *,
    align_right: bool = False,
    text_color: tuple[int, int, int] = (232, 237, 245),
) -> None:
    clean = text.strip()
    if not clean:
        return
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    font = _font(14, clean, bold=True)
    tw = _text_width(odraw, clean, font)
    pad_x, pad_y = 12, 6
    pw = int(tw + pad_x * 2)
    ph = 26
    px = x - pw if align_right else x
    odraw.rounded_rectangle(
        [px, y, px + pw, y + ph],
        radius=6,
        fill=(10, 12, 16, 204),
        outline=(255, 255, 255, 36),
        width=1,
    )
    odraw.text((px + pad_x, y + pad_y - 1), clean, fill=(*text_color, 255), font=font)
    composited = Image.alpha_composite(canvas.convert("RGBA"), overlay)
    canvas.paste(composited.convert("RGB"))


def compose_frame(
    image_path: Path,
    script_lines: list[str],
    out_path: Path,
    *,
    width: int = 1280,
    height: int = 720,
    image_height: int = 536,
    lut: dict[str, Any] | None = None,
    time_grade: str = "",
    header_text: str = "",
    badge_right: str = "",
    action_text: str = "",
    dialogue_turns: list[tuple[str, str]] | None = None,
    silent: bool = False,
) -> Path:
    canvas = Image.new("RGB", (width, height), (10, 12, 16))
    clean_turns = (
        []
        if silent
        else [
            (str(spk).strip(), str(txt).strip())
            for spk, txt in (dialogue_turns or [])
            if str(txt).strip()
        ]
    )
    clean_action = "" if silent else " ".join(str(action_text or "").split())
    clean_lines = [] if silent else [str(line).strip() for line in script_lines if str(line).strip()]
    has_bottom_strip = (not silent) and bool(clean_turns or clean_action or clean_lines)
    eff_img_h = image_height if has_bottom_strip else height
    top_pad = 10 if has_bottom_strip else 0

    with Image.open(image_path) as im:
        im = apply_lut(im.convert("RGB"), lut)
        from storyboard.scene_continuity import video_grade_id

        time_grade = video_grade_id(time_grade)
        if time_grade in TIME_OF_DAY_GRADES:
            im = apply_lut(im, TIME_OF_DAY_GRADES[time_grade])
        # Upscale smaller stills cleanly up to (width - 20, eff_img_h) keeping aspect ratio
        max_w = width if not has_bottom_strip else width - 20
        scale = min(max_w / max(1, im.width), eff_img_h / max(1, im.height))
        new_w = max(1, int(round(im.width * scale)))
        new_h = max(1, int(round(im.height * scale)))
        im = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
        x = (width - im.width) // 2
        y = top_pad + (eff_img_h - im.height) // 2
        canvas.paste(im, (x, max(0, y)))

    draw = ImageDraw.Draw(canvas)
    if has_bottom_strip:
        draw.rectangle([x - 1, y - 1, x + im.width, y + im.height], outline=(38, 44, 54), width=1)
        strip_top = top_pad + eff_img_h + 10
        draw.line([(0, strip_top - 1), (width, strip_top - 1)], fill=(40, 46, 58), width=1)
    else:
        strip_top = height

    if header_text:
        _draw_pill(canvas, header_text, x + 14, y + 12, text_color=(242, 201, 107))
    if badge_right:
        _draw_pill(canvas, badge_right, x + im.width - 14, y + 12, align_right=True, text_color=(200, 214, 232))

    if not has_bottom_strip:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path, format="JPEG", quality=92)
        return out_path

    caption_lines = [f"{speaker}: {text}" if speaker else text for speaker, text in clean_turns] or clean_lines
    if clean_action and caption_lines[:1] != [clean_action]:
        caption_lines = [clean_action, *caption_lines]
    if _needs_complex_shaping(" ".join(caption_lines)) and _resolve_ffmpeg():
        with tempfile.TemporaryDirectory() as tmp:
            bg_path = Path(tmp) / "bg.jpg"
            canvas.save(bg_path, format="JPEG", quality=92)
            if _burn_caption_with_libass(
                bg_path,
                caption_lines,
                out_path,
                width=width,
                height=height,
                image_height=strip_top - 10,
                action_text=clean_action,
                dialogue_turns=clean_turns,
            ):
                return out_path

    draw = ImageDraw.Draw(canvas)
    pad_x = 56
    max_text_w = float(width - pad_x * 2)
    cur_y = strip_top + 14

    if clean_turns:
        if clean_action:
            act_font = _font(17, clean_action, italic=True)
            act_line = _truncate_measured(draw, clean_action, act_font, max_text_w)
            draw.text((pad_x, cur_y), act_line, fill=(154, 170, 194), font=act_font)
            cur_y += 30
        else:
            cur_y += 6

        avail_h = (height - 14) - cur_y
        chosen_layout: tuple[int, list[tuple[str, str, list[str], float, ImageFont.ImageFont, ImageFont.ImageFont]]] | None = None
        for fsize in (23, 21, 19, 17, 15):
            spk_font = _font(fsize, " ".join(s for s, _ in clean_turns), bold=True)
            txt_font = _font(fsize, " ".join(t for _, t in clean_turns))
            line_h = int(round(fsize * 1.32))
            turn_gap = 8
            total_h = 0
            entries = []
            for idx, (spk, txt) in enumerate(clean_turns):
                prefix = f"{spk}: " if spk else ""
                spk_w = _text_width(draw, prefix, spk_font) if prefix else 0.0
                # If speaker prefix is unusually long, put quote on full-width line cleanly below or wrap with capped indent
                first_w = max_text_w - spk_w
                quoted = f"“{txt}”" if not (txt.startswith("“") or txt.startswith('"')) else txt
                if prefix and first_w < 320:
                    wrapped = _wrap_measured(draw, quoted, txt_font, max_text_w)
                    entries.append((prefix, quoted, wrapped, -1.0, spk_font, txt_font))
                    total_h += line_h * (1 + len(wrapped))
                else:
                    wrapped = _wrap_measured(draw, quoted, txt_font, max_text_w - min(spk_w, 200.0), first_line_width=first_w)
                    entries.append((prefix, quoted, wrapped, spk_w, spk_font, txt_font))
                    total_h += line_h * len(wrapped)
                if idx < len(clean_turns) - 1:
                    total_h += turn_gap
            chosen_layout = (line_h, entries)
            if total_h <= avail_h:
                break

        assert chosen_layout is not None
        line_h, entries = chosen_layout
        for idx, (prefix, _, wrapped, spk_w, spk_font, txt_font) in enumerate(entries):
            if spk_w < 0:
                draw.text((pad_x, cur_y), prefix.rstrip(), fill=(242, 201, 107), font=spk_font)
                cur_y += line_h
                for ln in wrapped:
                    if cur_y + line_h > height - 4:
                        break
                    draw.text((pad_x, cur_y), ln, fill=(245, 247, 250), font=txt_font)
                    cur_y += line_h
            else:
                cont_indent = min(spk_w, 200.0)
                if prefix:
                    draw.text((pad_x, cur_y), prefix, fill=(242, 201, 107), font=spk_font)
                for li, ln in enumerate(wrapped):
                    if cur_y + line_h > height - 4:
                        break
                    lx = pad_x + (spk_w if li == 0 else cont_indent)
                    draw.text((lx, cur_y), ln, fill=(245, 247, 250), font=txt_font)
                    cur_y += line_h
            cur_y += 8
    elif clean_action:
        tag_font = _font(13, "SILENT BEAT", bold=True)
        draw.text((pad_x, cur_y), "SILENT BEAT", fill=(127, 145, 171), font=tag_font)
        cur_y += 24
        for fsize in (23, 21, 19, 17):
            act_font = _font(fsize, clean_action)
            wrapped = _wrap_measured(draw, clean_action, act_font, max_text_w)
            line_h = int(round(fsize * 1.35))
            if len(wrapped) * line_h <= (height - 16 - cur_y):
                break
        for ln in wrapped[:4]:
            draw.text((pad_x, cur_y), ln, fill=(234, 238, 246), font=act_font)
            cur_y += line_h
    else:
        for raw in clean_lines:
            font = _font(21, raw)
            for line in _wrap_measured(draw, raw, font, max_text_w) or [""]:
                draw.text((pad_x, cur_y), line, fill=(238, 241, 246), font=font)
                cur_y += 28
                if cur_y > height - 20:
                    break

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="JPEG", quality=92)
    return out_path


def stitch_frames(
    frame_paths: list[Path],
    out_mp4: Path,
    durations: list[float],
    *,
    fps: int = 24,
) -> Path:
    ffmpeg = _resolve_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH (install ffmpeg or imageio-ffmpeg)")
    if not frame_paths:
        raise ValueError("No frames to stitch")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_mp4.parent) as tmp:
        work = Path(tmp)
        staged = work / out_mp4.name
        list_file = work / "list.txt"
        lines = []
        for path, dur in zip(frame_paths, durations):
            # ffmpeg concat demuxer (POSIX slashes for Windows reliability)
            posix = path.resolve().as_posix().replace("'", "'\\''")
            lines.append(f"file '{posix}'")
            lines.append(f"duration {max(0.5, float(dur))}")
        last_posix = frame_paths[-1].resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{last_posix}'")
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-vf",
            f"fps={fps},format=yuv420p",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(staged),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if r.returncode != 0 or not staged.is_file():
            raise RuntimeError(r.stderr or r.stdout or "ffmpeg failed")
        staged.replace(out_mp4)
    return out_mp4
