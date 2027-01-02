"""CPU-safe pure-Python tests for picker formatting, integrity, and socket helpers."""

from __future__ import annotations

import hashlib
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bundle_integrity as bi  # noqa: E402
import candidate_norm as cn  # noqa: E402
import unix_socket as us  # noqa: E402
import v5_format as v5  # noqa: E402


class TestPickerPureHelpers(unittest.TestCase):
    def test_bundle_integrity_id_and_sha256(self) -> None:
        self.assertTrue(bi.valid_bundle_id("ettin400m-set-v6b-s42"))
        self.assertFalse(bi.valid_bundle_id("../escape"))
        self.assertFalse(bi.valid_bundle_id(""))
        with tempfile.TemporaryDirectory(prefix="pertinax-picker-pure-") as tmp:
            p = Path(tmp) / "weights.bin"
            payload = b"pertinax-integrity-check"
            p.write_bytes(payload)
            self.assertEqual(bi.file_sha256(p), hashlib.sha256(payload).hexdigest())

    def test_candidate_norm_and_atomic_jsonl(self) -> None:
        cleaned = cn.clean_text("  Save\n [SEP] Changes  ", ("[SEP]",))
        self.assertNotIn("[SEP]", cleaned)
        self.assertIn("Save", cleaned)
        serialized = cn.format_candidate("button", "Save", "toolbar", "enabled", "")
        self.assertIn("button", serialized)
        self.assertIn("Save", serialized)
        self.assertGreater(cn.candidate_token_count(serialized), 0)
        with tempfile.TemporaryDirectory(prefix="pertinax-picker-jsonl-") as tmp:
            out = Path(tmp) / "rows.jsonl"
            cn.atomic_write_jsonl(out, [{"id": "e1", "label": 1}])
            self.assertEqual(out.read_text(encoding="utf-8").strip(), '{"id": "e1", "label": 1}')

    def test_v5_format_verb_extraction_hoist_and_auroc(self) -> None:
        clean_q, verb = v5.extract_verb_and_clean_query("[click] Submit button")
        self.assertEqual(verb, "click")
        self.assertEqual(clean_q, "Submit button")
        clean_q2, verb2 = v5.extract_verb_and_clean_query("Email [op:fill]")
        self.assertEqual(verb2, "fill")
        self.assertEqual(clean_q2, "Email")

        cands = [
            "button | Save | Main Toolbar > Form | enabled | ",
            "button | Cancel | Main Toolbar > Form | enabled | ",
            "button | Reset | Main Toolbar > Form | enabled | ",
        ]
        hoisted_title, hoisted_cands = v5.hoist_shared_ancestor(cands)
        self.assertIn("Main Toolbar", hoisted_title)
        self.assertEqual(len(hoisted_cands), 3)
        q_fmt, c_fmt, eff_verb = v5.format_v5_row("[click] Save", cands, hoist_title=True)
        self.assertEqual(len(c_fmt), 3)
        self.assertEqual(eff_verb, "click")
        self.assertIn("Save", q_fmt)
        self.assertEqual(v5.compute_auroc([0.9, 0.8], [0.1, 0.2]), 1.0)

    def test_unix_socket_bind_and_cleanup_enforces_private_mode(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pertinax-picker-sock-") as tmp:
            sock_path = Path(tmp) / "run" / "picker.sock"
            srv, inode = us.bind_unix_socket(sock_path)
            try:
                self.assertTrue(sock_path.exists())
                self.assertEqual(stat.S_IMODE(sock_path.stat().st_mode), 0o600)
                self.assertEqual(stat.S_IMODE(sock_path.parent.stat().st_mode), 0o700)
            finally:
                srv.close()
                us.cleanup_unix_socket(sock_path, inode)
            self.assertFalse(sock_path.exists())
            self.assertFalse(os.path.lexists(sock_path))


if __name__ == "__main__":
    unittest.main()
