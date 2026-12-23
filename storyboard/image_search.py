"""Google Custom Search (image) for cast likeness lookup.

Requires:
  GOOGLE_CSE_API_KEY  (or GOOGLE_API_KEY)
  GOOGLE_CSE_CX       Custom Search Engine ID with Image search enabled

Create a Programmable Search Engine at https://programmablesearchengine.google.com/
and turn on "Image search" + "Search the entire web".
"""
from __future__ import annotations

import ipaddress
import json
import os
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from storyboard.offline_mode import require_online

try:
    from dotenv import load_dotenv

    _app = Path(__file__).resolve().parents[1]
    load_dotenv(_app / ".env")
except Exception:
    pass

_SESSIONS: dict[str, dict[str, Any]] = {}
_SESSION_TTL_SEC = 30 * 60
_MAX_SESSIONS = 64
_UA = "ScriptBox/1.0 (+local storyboard likeness search)"


def cse_configured() -> bool:
    return bool(_api_key() and _cx())


def _api_key() -> str:
    return (
        os.environ.get("GOOGLE_CSE_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or ""
    ).strip()


def _cx() -> str:
    return (os.environ.get("GOOGLE_CSE_CX") or "").strip()


def _prune_sessions() -> None:
    now = time.time()
    dead = [k for k, v in _SESSIONS.items() if now - float(v.get("created", 0)) > _SESSION_TTL_SEC]
    for k in dead:
        _SESSIONS.pop(k, None)
    if len(_SESSIONS) <= _MAX_SESSIONS:
        return
    oldest = sorted(_SESSIONS.items(), key=lambda kv: float(kv[1].get("created", 0)))
    for k, _ in oldest[: max(0, len(_SESSIONS) - _MAX_SESSIONS)]:
        _SESSIONS.pop(k, None)


def search_google_images(query: str, *, num: int = 10) -> dict[str, Any]:
    """Search Google Images via Custom Search JSON API. Returns session + results."""
    require_online("Image search")
    q = (query or "").strip()
    if len(q) < 2:
        raise ValueError("Enter at least 2 characters to search.")
    if not cse_configured():
        raise RuntimeError(
            "Google image search is not configured. Set GOOGLE_CSE_API_KEY and "
            "GOOGLE_CSE_CX in .env (Programmable Search Engine with Image search on)."
        )
    n = max(1, min(int(num), 10))  # CSE max per request is 10
    params = urllib.parse.urlencode(
        {
            "key": _api_key(),
            "cx": _cx(),
            "q": q,
            "searchType": "image",
            "num": str(n),
            "safe": "active",
            "imgType": "face",
        }
    )
    url = f"https://www.googleapis.com/customsearch/v1?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Google image search failed ({exc.code}): {detail}") from exc
    except Exception as exc:
        raise RuntimeError(f"Google image search failed: {exc}") from exc

    items: list[dict[str, Any]] = []
    by_id: dict[str, str] = {}
    for raw in payload.get("items") or []:
        link = str(raw.get("link") or "").strip()
        if not link.startswith(("http://", "https://")):
            continue
        rid = uuid.uuid4().hex[:12]
        image = raw.get("image") or {}
        thumb = str(image.get("thumbnailLink") or link).strip()
        by_id[rid] = link
        items.append(
            {
                "id": rid,
                "title": str(raw.get("title") or "")[:160],
                "thumb_url": thumb,
                "width": image.get("width"),
                "height": image.get("height"),
                "context_url": str(image.get("contextLink") or "")[:300],
            }
        )

    _prune_sessions()
    sid = uuid.uuid4().hex
    _SESSIONS[sid] = {"created": time.time(), "query": q, "by_id": by_id}
    return {
        "ok": True,
        "configured": True,
        "session_id": sid,
        "query": q,
        "results": items,
        "count": len(items),
    }


def resolve_search_result_url(session_id: str, result_id: str) -> str:
    _prune_sessions()
    sess = _SESSIONS.get((session_id or "").strip())
    if not sess:
        raise KeyError("Search session expired — run the search again.")
    url = (sess.get("by_id") or {}).get((result_id or "").strip())
    if not url:
        raise KeyError("That image is not in this search session.")
    return str(url)


def _host_is_public(hostname: str) -> bool:
    host = (hostname or "").strip().lower().rstrip(".")
    if not host or host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    if not infos:
        return False
    for info in infos:
        ip_str = info[4][0]
        try:
            ip = ipaddress.ip_address(ip_str)
        except ValueError:
            return False
        if not ip.is_global or (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_reserved
            or ip.is_multicast
            or ip.is_unspecified
        ):
            return False
    return True


def _validate_public_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only http(s) image URLs are allowed.")
    if not parsed.hostname or not _host_is_public(parsed.hostname):
        raise ValueError("Image host is not allowed.")


class _PublicRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_public_image(url: str, *, max_bytes: int = 12 * 1024 * 1024) -> bytes:
    """Fetch an image from a public http(s) URL with basic SSRF guards."""
    require_online("Image download")
    _validate_public_url(url)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _UA,
            "Accept": "image/*,*/*;q=0.8",
        },
    )
    opener = urllib.request.build_opener(_PublicRedirectHandler())
    try:
        with opener.open(req, timeout=30) as resp:
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = resp.read(64 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError("Image too large (max 12MB).")
                chunks.append(chunk)
            data = b"".join(chunks)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Could not download image ({exc.code}).") from exc
    except ValueError:
        raise
    except Exception as exc:
        raise RuntimeError(f"Could not download image: {exc}") from exc
    if not data:
        raise ValueError("Empty image download.")
    return data
