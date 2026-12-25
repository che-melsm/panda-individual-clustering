"""Match query embeddings against an exported candidate individual library.

The exported centroids are L2-normalized embeddings. Cosine similarity is
therefore a dot product. A query is assigned to the nearest centroid only when
its similarity reaches ``--threshold``; otherwise it is reported as a
candidate-new individual.

The default threshold 0.28 comes from the original project notes and has not
been calibrated or validated in this cleaned public snapshot.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, eps)).astype(np.float32)


def match_embeddings(
    queries: np.ndarray,
    centroids: np.ndarray,
    label_order: list[int],
    threshold: float,
) -> list[dict]:
    """Return nearest-centroid matches for an (n, d) query matrix."""
    q = np.asarray(queries, dtype=np.float32)
    c = np.asarray(centroids, dtype=np.float32)
    if q.ndim == 1:
        q = q.reshape(1, -1)
    if c.ndim != 2 or q.ndim != 2:
        raise ValueError("queries and centroids must be 2-D arrays")
    if c.shape[1] != q.shape[1]:
        raise ValueError(f"dimension mismatch: queries {q.shape[1]} vs centroids {c.shape[1]}")
    if c.shape[0] != len(label_order):
        raise ValueError("centroids row count must equal label_order length")
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if c.shape[0] == 0:
        raise ValueError("centroids must contain at least one row")
    # Invalid vectors have no cosine direction, not evidence of a new individual.
    for name, vectors in (("queries", q), ("centroids", c)):
        if not np.isfinite(vectors).all() or not np.any(vectors, axis=1).all():
            raise ValueError(f"{name} must contain only finite, nonzero vectors")
    q = l2_normalize_rows(q)
    c = l2_normalize_rows(c)
    sims = q @ c.T
    best_idx = np.argmax(sims, axis=1)
    best_sim = sims[np.arange(q.shape[0]), best_idx]
    rows: list[dict] = []
    for i, (idx, sim) in enumerate(zip(best_idx.tolist(), best_sim.tolist())):
        accepted = bool(sim >= threshold)
        nearest_label = int(label_order[idx])
        rows.append(
            {
                "query_index": i,
                "accepted": accepted,
                "assigned_label": nearest_label if accepted else None,
                "nearest_label": nearest_label,
                "similarity": float(sim),
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Query an exported candidate individual centroid library.")
    p.add_argument("--queries", type=Path, required=True, help="query features .npy, shape (n, d)")
    p.add_argument("--centroids", type=Path, required=True, help="centroids.npy from export_individual_library.py")
    p.add_argument("--label-order", type=Path, required=True, help="individual_label_order.json")
    p.add_argument("--threshold", type=float, default=0.28, help="cosine-similarity cutoff (project note; not calibrated)")
    p.add_argument("--out", type=Path, default=None, help="optional JSON output path")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    queries = np.load(args.queries)
    centroids = np.load(args.centroids)
    label_order = [int(x) for x in json.loads(args.label_order.read_text(encoding="utf-8"))]
    rows = match_embeddings(queries, centroids, label_order, args.threshold)
    payload = {
        "threshold": args.threshold,
        "threshold_note": "Project-note value; not calibrated or validated in this release.",
        "n_queries": len(rows),
        "n_accepted": sum(1 for r in rows if r["accepted"]),
        "n_candidate_new": sum(1 for r in rows if not r["accepted"]),
        "matches": rows,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
