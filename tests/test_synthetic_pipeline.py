"""Synthetic smoke test for the clustering -> refinement -> library -> query path.

The test never needs real images or project data. It creates four well-separated
synthetic embedding clusters, runs the real scripts as subprocesses, and checks
that the exported library can answer a query in the documented shape.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
from match_library import match_embeddings  # noqa: E402


def run_script(name: str, *args: object) -> None:
    cmd = [sys.executable, str(SRC / name), *map(str, args)]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise AssertionError(
            f"{name} failed (exit {proc.returncode})\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )


class SyntheticPipelineTest(unittest.TestCase):
    def test_invalid_vectors_are_not_reported_as_new_individuals(self) -> None:
        for bad in ([np.nan, 1], [np.inf, 0], [0, 0]):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "queries"):
                    match_embeddings(bad, [[1, 0]], [7], threshold=0.28)
                with self.assertRaisesRegex(ValueError, "centroids"):
                    match_embeddings([1, 0], [[1, 0], bad], [7, 9], threshold=0.28)
        with self.assertRaisesRegex(ValueError, "centroids"):
            match_embeddings([1, 0], np.empty((0, 2)), [], threshold=0.28)
        with self.assertRaisesRegex(ValueError, "threshold"):
            match_embeddings([1, 0], [[1, 0]], [7], threshold=np.nan)

    def test_exact_threshold_is_inclusive_for_single_query(self) -> None:
        row, = match_embeddings([3, 0], [[2, 0]], [7], threshold=1.0)
        self.assertTrue(row["accepted"])
        self.assertEqual(row["assigned_label"], 7)
        self.assertEqual(row["similarity"], 1.0)

    def test_two_stage_clustering_export_and_match(self) -> None:
        rng = np.random.default_rng(42)
        n_groups, per_group, dim = 4, 6, 16
        centers = rng.normal(size=(n_groups, dim)).astype(np.float32)
        centers /= np.linalg.norm(centers, axis=1, keepdims=True)
        rows = []
        for center in centers:
            rows.append(center + 0.01 * rng.normal(size=(per_group, dim)).astype(np.float32))
        x = np.vstack(rows).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        n = x.shape[0]
        rel_paths = [f"synthetic_{i:02d}.jpg" for i in range(n)]

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            np.save(work / "features.npy", x)
            (work / "manifest.json").write_text(
                json.dumps(
                    {"image_root": "synthetic-demo", "model": "synthetic_unit_vectors", "rel_paths": rel_paths}
                ),
                encoding="utf-8",
            )
            run_script(
                "cluster_hdbscan_from_features.py",
                "--work-dir", work,
                "--cluster-selection-epsilon", 0.15,
                "--min-cluster-size", 2,
                "--min-samples", 1,
                "--out-prefix", "stage1_",
            )
            stage1_path = work / "stage1_cluster_labels.json"
            self.assertTrue(stage1_path.is_file())
            stage1 = json.loads(stage1_path.read_text(encoding="utf-8"))
            stage1_clusters = sorted({int(v) for v in stage1["labels"] if int(v) != -1})
            self.assertGreaterEqual(len(stage1_clusters), 2, "synthetic clusters should be separated")

            run_script(
                "refine_noise_hdbscan.py",
                "--cluster-labels", stage1_path,
                "--features-npy", work / "features.npy",
                "--out-dir", work / "refined",
                "--out-prefix", "refined_",
                "--stage2-cse", 0.12,
            )
            refined_path = work / "refined" / "refined_cluster_labels.json"
            self.assertTrue(refined_path.is_file())
            refined = json.loads(refined_path.read_text(encoding="utf-8"))
            self.assertEqual(len(refined["labels"]), n)
            self.assertNotIn(-1, refined["labels"], "stage 2 must not leave raw noise labels")

            run_script(
                "export_individual_library.py",
                "--cluster-labels", refined_path,
                "--features-npy", work / "features.npy",
                "--out-dir", work / "library",
            )
            library = json.loads((work / "library" / "manifest.json").read_text(encoding="utf-8"))
            labels = json.loads((work / "library" / "individual_label_order.json").read_text(encoding="utf-8"))
            centroids = np.load(work / "library" / "centroids.npy")
            self.assertEqual(library["n_individuals"], len(set(refined["labels"])))
            self.assertEqual(centroids.shape[0], library["n_individuals"])
            self.assertEqual(centroids.shape[1], dim)

            found = match_embeddings(x[:2], centroids, labels, threshold=-1.0)
            self.assertEqual(len(found), 2)
            self.assertTrue(all(r["accepted"] for r in found))
            fresh = match_embeddings(x[:2], centroids, labels, threshold=1.01)
            self.assertTrue(all(not r["accepted"] for r in fresh))
            self.assertTrue(all(r["assigned_label"] is None for r in fresh))


if __name__ == "__main__":
    unittest.main()
