"""Patch-count consistency between docs and ``patches/*.patch`` on disk."""
import importlib.util
import pathlib
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "check_hygiene", ROOT / "scripts" / "check_hygiene.py")
check_hygiene = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_hygiene)


def _make_tree(tmp: pathlib.Path, agents_count: int, chain_names: list[str],
               disk_names: list[str]) -> pathlib.Path:
    (tmp / "patches").mkdir()
    for name in disk_names:
        (tmp / "patches" / name).write_text("", encoding="utf-8")
    (tmp / "AGENTS.md").write_text(
        f"plus {agents_count} audited patches\nlocked: {agents_count} patches\n",
        encoding="utf-8")
    rows = "\n".join(
        f"| {i} | `{name}` | `{'0' * 64}` |"
        for i, name in enumerate(chain_names, start=1))
    (tmp / "patches" / "CONTEXT.md").write_text(rows + "\n", encoding="utf-8")
    return tmp


class PatchCountConsistencyTests(unittest.TestCase):
    def test_real_repo_agrees(self):
        self.assertEqual(check_hygiene.check_patch_count_consistency(ROOT), [])

    def test_agreeing_tree_passes(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = _make_tree(pathlib.Path(td), 2, ["a.patch", "b.patch"],
                             ["a.patch", "b.patch"])
            self.assertEqual(check_hygiene.check_patch_count_consistency(tmp), [])

    def test_mismatch_is_reported(self):
        with tempfile.TemporaryDirectory() as td:
            # AGENTS.md and CONTEXT.md say 2, but only one patch is on disk.
            tmp = _make_tree(pathlib.Path(td), 2, ["a.patch", "b.patch"],
                             ["a.patch"])
            errors = check_hygiene.check_patch_count_consistency(tmp)
            self.assertTrue(any("AGENTS.md" in e for e in errors), errors)
            self.assertTrue(any("patches/CONTEXT.md" in e for e in errors), errors)


if __name__ == "__main__":
    unittest.main()
