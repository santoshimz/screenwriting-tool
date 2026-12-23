import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from storyboard.atomic_store import publish_json


class AtomicStoreTests(unittest.TestCase):
    def test_windows_lock_retries_are_bounded(self):
        locked = PermissionError()
        locked.winerror = 32
        with tempfile.TemporaryDirectory() as folder, patch("storyboard.atomic_store.time.sleep") as sleep:
            path = Path(folder) / "data.json"
            publish_json(path, {})
            with patch.object(Path, "replace", side_effect=locked) as replace:
                with self.assertRaises(PermissionError):
                    publish_json(path, {"new": True})
                self.assertEqual(replace.call_count, 5)
                self.assertEqual(sleep.call_count, 4)
            self.assertEqual(path.read_text().strip(), "{}")
            self.assertEqual(list(path.parent.iterdir()), [path])
