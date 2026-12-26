"""Backward-compatible entry point for the repo tests.

The tests themselves live in ``test_repo_patches.py``,
``test_repo_scripts.py``, ``test_repo_results.py``, and
``test_repo_docs.py``.  Importing this module defines no tests, so
``python -I -m unittest discover -s tests`` does not double-discover
them; running this file as a script discovers and runs all four
modules once.
"""
import pathlib
import sys
import unittest


if __name__ == "__main__":
    here = pathlib.Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    suite = unittest.TestLoader().discover(start_dir=str(here), top_level_dir=str(here))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
