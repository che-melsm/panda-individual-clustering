"""
从 refined_cluster_labels.json + 对比特征导出「个体库」交付包：
- manifest.json：每个个体 id、类别、相对图像路径列表
- centroids.npy：按个体均值特征后 L2 归一（与监测系统余弦匹配一致）
- individual_label_order.json：centroids.npy 第 i 行对应的整数标签
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = SCRIPT_DIR.parent


def l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return (x / n).astype(np.float32)


def category_for_label(
    lab: int,
    singleton_set: set[int],
    micro_set: set[int],
    large_set: set[int],
) -> str:
    if lab in singleton_set:
        return "singleton"
    if lab in micro_set:
        return "micro_cluster"
    if lab in large_set:
        return "noise_subgroup_large"
    return "primary_cluster"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="导出个体库 manifest + 质心特征")
    p.add_argument(
        "--cluster-labels",
        type=Path,
        default=DATASET_ROOT
        / "output"
        / "dinov2_contrastive"
        / "refined_cse028"
        / "refined_cluster_labels.json",
    )
    p.add_argument(
        "--features-npy",
        type=Path,
        default=DATASET_ROOT / "output" / "dinov2_contrastive" / "features.npy",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DATASET_ROOT
        / "output"
        / "dinov2_contrastive"
        / "refined_cse028"
        / "individual_library",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    lab_path = args.cluster_labels.resolve()
    feat_path = args.features_npy.resolve()
    if not lab_path.is_file() or not feat_path.is_file():
        print("缺少 cluster-labels 或 features-npy", file=sys.stderr)
        return 1

    data = json.loads(lab_path.read_text(encoding="utf-8"))
    rel_paths: list[str] = data["rel_paths"]
    image_root = data["image_root"]
    labels = [int(x) for x in data["labels"]]
    legend = data.get("refinement_legend", {})
    singleton_set = set(int(x) for x in legend.get("singleton_final_ids", []))
    micro_set = set(int(x) for x in legend.get("micro_cluster_final_ids", []))
    large_set = set(int(x) for x in legend.get("noise_subgroup_large_final_ids", []))

    x = np.load(feat_path).astype(np.float32)
    if x.shape[0] != len(rel_paths):
        print("特征与 rel_paths 行数不一致", file=sys.stderr)
        return 1

    by_label: dict[int, list[int]] = defaultdict(list)
    for i, lab in enumerate(labels):
        by_label[lab].append(i)

    sorted_labels = sorted(by_label.keys())
    individuals: list[dict] = []
    centroids: list[np.ndarray] = []

    for lab in sorted_labels:
        idx = by_label[lab]
        paths = [rel_paths[i] for i in idx]
        feat_rows = x[idx]
        c = feat_rows.mean(axis=0)
        c = l2_normalize_rows(c.reshape(1, -1))[0]
        centroids.append(c)
        individuals.append(
            {
                "label": lab,
                "stable_id": f"panda_ind_{lab}",
                "category": category_for_label(lab, singleton_set, micro_set, large_set),
                "n_images": len(paths),
                "rel_paths": paths,
            }
        )

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cmat = np.stack(centroids, axis=0)

    manifest = {
        "schema_version": 1,
        "image_root": image_root,
        "feature_dim": int(x.shape[1]),
        "feature_source_npy": str(feat_path),
        "cluster_labels_source": str(lab_path),
        "embedding": "dinov2_contrastive_mlp_infonce_L2_row",
        "centroid_rule": "mean_of_member_features_then_L2_normalize",
        "n_individuals": len(individuals),
        "individuals": individuals,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    np.save(out_dir / "centroids.npy", cmat)
    (out_dir / "individual_label_order.json").write_text(
        json.dumps(sorted_labels, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"个体数: {len(individuals)}")
    print(f"已写入: {out_dir / 'manifest.json'}")
    print(f"已写入: {out_dir / 'centroids.npy'}  shape={cmat.shape}")
    print(f"已写入: {out_dir / 'individual_label_order.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
