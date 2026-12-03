# -*- coding: utf-8 -*-
"""强隔离自检单测：确保 ship_code 内所有源码零引用外部目录或历史包。"""
import os
import re
import unittest

import config


FORBIDDEN_PATTERNS = (
    r"\bdownstream_a\b",
    r"\bupside\b",
    r"\b2d_try\b",
    r"\bagenticcontrol_try\b",
    r"\bcontrolagent_try\b",
    r"\bAPPT_try\b",
    r"\b_archive\b",
)


class TestSelfContainedIsolation(unittest.TestCase):
    def test_no_external_references_in_source(self):
        root = config.ROOT
        violations = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in (".git", "__pycache__", "logs", "results")]
            for fn in filenames:
                if not fn.endswith(".py"):
                    continue
                fpath = os.path.join(dirpath, fn)
                rel = os.path.relpath(fpath, root)
                if rel.replace("\\", "/") == "tests/test_isolation.py":
                    continue
                with open(fpath, "r", encoding="utf-8") as fh:
                    txt = fh.read()
                for pat in FORBIDDEN_PATTERNS:
                    if re.search(pat, txt):
                        violations.append((rel, pat))
        self.assertEqual(violations, [], f"Found forbidden external references: {violations}")

    def test_local_calibration_files_present(self):
        for fid in ("B2", "B3"):
            for ex in ("ideal", "pid_aw_lpf"):
                p = config.calibration_path(fid, ex)
                self.assertTrue(os.path.isfile(p), f"Missing {p}")


if __name__ == "__main__":
    unittest.main()
