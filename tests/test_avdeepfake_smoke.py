import ast
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJ = ROOT / "projet_integrateur_IA"
sys.path.insert(0, str(PROJ))

import stratified_sample  # noqa: E402


class AvDeepfakeSmokeTests(unittest.TestCase):
    def test_all_python_sources_parse_cleanly(self):
        py_files = sorted(PROJ.rglob("*.py"))
        self.assertGreater(len(py_files), 20)
        for path in py_files:
            with self.subTest(file=str(path.relative_to(ROOT))):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_stratified_sample_preserves_ratio_and_determinism(self):
        metadata = [
            {"file": f"real_{i}.mp4", "fake_segments": [], "visual_fake_segments": [], "audio_fake_segments": []}
            for i in range(10)
        ] + [
            {"file": f"fake_{i}.mp4", "fake_segments": [[0.2, 0.8]], "visual_fake_segments": [[0.2, 0.8]], "audio_fake_segments": []}
            for i in range(10)
        ]
        s1, stats1 = stratified_sample.stratified_sample(metadata, target_size=8, real_ratio=0.25, seed=42)
        s2, stats2 = stratified_sample.stratified_sample(metadata, target_size=8, real_ratio=0.25, seed=42)
        self.assertEqual([e["file"] for e in s1], [e["file"] for e in s2])
        self.assertEqual(stats1, stats2)
        self.assertEqual(stats1["real_sampled"], 2)
        self.assertEqual(stats1["fake_sampled"], 6)
        self.assertEqual(len({e["file"] for e in s1}), 8)

    def test_saved_evaluation_summaries_are_finite_and_consistent(self):
        xception_summary = json.loads((PROJ / "results" / "xception_subset5000_maxscore" / "metrics_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(xception_summary["n_samples"], 985980)
        self.assertTrue(math.isfinite(xception_summary["roc_auc"]))
        cm = xception_summary["confusion_matrix"]
        self.assertEqual(sum(sum(row) for row in cm), xception_summary["n_samples"])

        batfd_summary = json.loads((PROJ / "results" / "batfd_subset5000_epoch39_paper" / "metrics_summary.json").read_text(encoding="utf-8"))
        official = batfd_summary["official_batfd_metrics"]
        self.assertAlmostEqual(
            official["official_score"],
            0.5 * (official["ap_mean"] + official["ar_mean"]),
            places=6,
        )
        diag = batfd_summary["clip_level_diagnostics"]
        self.assertEqual(sum(sum(row) for row in diag["confusion_matrix"]), diag["n_samples"])


if __name__ == "__main__":
    unittest.main()
