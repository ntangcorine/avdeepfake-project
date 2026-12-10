"""Exercise the actual CLI without downloading data or changing the fixture."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

class PlanCliTests(unittest.TestCase):
    def test_plan_reports_stratified_counts_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "train_metadata.json"
            data = [dict(file=f"{kind}_{i}.mp4",
                         fake_segments=[] if kind == "real" else [[0.2, 0.8]],
                         visual_fake_segments=[], audio_fake_segments=[])
                    for kind in ("real", "fake") for i in range(10)]
            path.write_text(json.dumps(data), encoding="utf-8")
            before = hashlib.sha256(path.read_bytes()).hexdigest()
            result = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", "-B",
                 str(ROOT / "projet_integrateur_IA/stratified_sample.py"),
                 "plan", "--data_root", str(root), "--splits", "train",
                 "--target_size", "8", "--real_ratio", "0.25", "--seed", "42"],
                capture_output=True, text=True, encoding="utf-8", timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Sampled   : real=2  fake=6", result.stdout)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)
            self.assertEqual([p.name for p in root.iterdir()], ["train_metadata.json"])

if __name__ == "__main__":
    unittest.main()
