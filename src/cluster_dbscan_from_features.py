"""
读取 features.npy + manifest.json，在 L2 特征上用余弦距离矩阵跑 DBSCAN（precomputed）。
输出 cluster_labels.json、individual_groups.json、聚类统计报告.txt。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.metrics.pairwise import cosine_similarity

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = SCRIPT_DIR.parent


def l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return (x / n).astype(np.float32)


def cosine_distance_matrix(x: np.ndarray) -> np.ndarray:
    x = l2_normalize_rows(x)
    sim = cosine_similarity(x)
    np.clip(sim, -1.0, 1.0, out=sim)
    dist = 1.0 - sim
    np.clip(dist, 0.0, 2.0, out=dist)
    np.fill_diagonal(dist, 0.0)
    return dist.astype(np.float64)


def build_groups(labels: list[int], rel_paths: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for lab, rp in zip(labels, rel_paths):
        key = str(int(lab))
        groups.setdefault(key, []).append(rp)
    return groups


def write_stats_report(
    path: Path,
    labels: np.ndarray,
    eps: float,
    min_samples: int,
    n_samples: int,
) -> None:
    labs = labels.tolist()
    c = Counter(labs)
    n_noise = int(c.get(-1, 0))
    cluster_ids = sorted(k for k in c if k != -1)
    n_clusters = len(cluster_ids)
    sizes = [c[k] for k in cluster_ids] if cluster_ids else [0]
    max_size = max(sizes) if sizes else 0

    lines = [
        "DBSCAN 聚类统计（余弦距离 precomputed，特征已 L2）",
        f"样本数: {n_samples}",
        f"eps: {eps}",
        f"min_samples: {min_samples}",
        f"簇个数（不含噪声）: {n_clusters}",
        f"噪声数（label=-1）: {n_noise}",
        f"噪声比例: {n_noise / max(n_samples, 1):.4f}",
        f"最大簇大小: {max_size}",
        "",
        "各簇规模（簇 id -> 数量）:",
    ]
    for k in cluster_ids:
        lines.append(f"  {k}: {c[k]}")
    if n_noise:
        lines.append(f"  -1: {n_noise}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DBSCAN（precomputed 余弦距离）")
    p.add_argument(
        "--work-dir",
        type=Path,
        default=DATASET_ROOT / "output" / "dinov2_cluster",
        help="含 features.npy 与 manifest.json 的目录",
    )
    p.add_argument("--eps", type=float, default=0.22, help="余弦距离阈值，越大簇越少")
    p.add_argument("--min-samples", type=int, default=2)
    p.add_argument(
        "--out-prefix",
        type=str,
        default="",
        help="输出文件名前缀，例如 eps022_",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    work: Path = args.work_dir.resolve()
    feat_path = work / "features.npy"
    man_path = work / "manifest.json"
    if not feat_path.is_file() or not man_path.is_file():
        print(f"缺少 {feat_path.name} 或 {man_path.name}，请先运行 extract_features_dinov2.py", file=sys.stderr)
        return 1

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    rel_paths = manifest["rel_paths"]
    image_root = manifest["image_root"]
    feature_backend = manifest.get("model", "unknown")

    x = np.load(feat_path)
    if x.shape[0] != len(rel_paths):
        print(
            f"行数不一致：features {x.shape[0]} vs rel_paths {len(rel_paths)}",
            file=sys.stderr,
        )
        return 1

    print(f"计算距离矩阵 N={x.shape[0]} …（可能占用较多内存）")
    dist = cosine_distance_matrix(x)
    clusterer = DBSCAN(eps=args.eps, min_samples=args.min_samples, metric="precomputed")
    labels = clusterer.fit_predict(dist)

    labels_list = [int(v) for v in labels.tolist()]
    cluster_payload = {
        "image_root": image_root,
        "rel_paths": rel_paths,
        "labels": labels_list,
        "eps": args.eps,
        "min_samples": args.min_samples,
        "metric": "precomputed_cosine_distance",
        "distance_definition": "d = 1 - cos_sim, clipped to [0, 2]",
        "feature_backend": feature_backend,
        "features_file": str(feat_path),
    }
    prefix = args.out_prefix
    labels_path = work / f"{prefix}cluster_labels.json"
    groups_path = work / f"{prefix}individual_groups.json"
    report_path = work / f"{prefix}聚类统计报告.txt"

    labels_path.write_text(
        json.dumps(cluster_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    groups = build_groups(labels_list, rel_paths)
    groups_path.write_text(json.dumps(groups, ensure_ascii=False, indent=2), encoding="utf-8")
    write_stats_report(report_path, labels, args.eps, args.min_samples, len(rel_paths))

    print(f"已写入：{labels_path.name}, {groups_path.name}, {report_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
