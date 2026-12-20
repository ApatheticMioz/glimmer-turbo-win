import hashlib, json, pathlib, unittest
ROOT = pathlib.Path(__file__).resolve().parent.parent
EXPECTED = {
    "patches/glimmer-turbo.patch": "8c469cf8338ea196b03c36d6c8f84667d71b90280475822e84ecc6e5a961db43",
    "patches/glimmer-w8-attn.patch": "01fa09db03f070cc35f29c950202ae35fbd4f38d921fa68ecb62350f269b9ead",
}
class RepoTests(unittest.TestCase):
    def test_patches(self):
        for rel, sha in EXPECTED.items():
            self.assertEqual(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), sha, rel)
    def test_results_json(self):
        for p in sorted((ROOT / "results").glob("*.json")):
            with self.subTest(file=p.name):
                json.loads(p.read_text(encoding="utf-8"))
    def test_manifest_files(self):
        m = json.loads((ROOT / "results/MANIFEST.json").read_text(encoding="utf-8"))
        for e in m["results"]:
            p = ROOT / "results" / e["file"]
            self.assertTrue(p.exists(), e["file"])
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), e["sha256"], e["file"])
    def test_build_script_hashes_both_patches(self):
        s = (ROOT / "scripts/build.ps1").read_text(encoding="utf-8")
        self.assertIn(EXPECTED["patches/glimmer-turbo.patch"], s)
        self.assertIn(EXPECTED["patches/glimmer-w8-attn.patch"], s)
if __name__ == "__main__":
    unittest.main()
