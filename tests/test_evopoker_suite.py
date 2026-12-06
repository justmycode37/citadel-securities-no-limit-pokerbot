"""Run the evopoker package tests as part of the main `tests` discovery.

CI's workflow file is pinned by the publication checksum manifest, so evopoker's
suite is pulled in from here instead of adding a separate workflow step.
"""
from __future__ import annotations

import unittest
from pathlib import Path


def load_tests(loader: unittest.TestLoader, tests: unittest.TestSuite, pattern: str | None) -> unittest.TestSuite:
    root = Path(__file__).resolve().parents[1]
    suite = unittest.TestSuite()
    suite.addTests(unittest.TestLoader().discover(
        str(root / "evopoker" / "tests"), pattern="test*.py", top_level_dir=str(root)))
    return suite
