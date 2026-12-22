"""
对第一次 HDBSCAN 的噪声点（label=-1）在相同特征上做二次 HDBSCAN，
将噪声中的 2~3 张「微簇」与更大子簇拆出并赋予新簇 id；
二次仍为噪声的点各赋予独立 id，并在元数据中标记为「单次个体」。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import hdbscan
import numpy as np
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
        k = str(int(lab))
        groups.setdefault(k, []).append(rp)
    return groups


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="噪声子集二次 HDBSCAN + 单次个体标记")
    p.add_argument(
        "--cluster-labels",
        type=Path,
        default=DATASET_ROOT
        / "output"
        / "dinov2_contrastive"
        / "hdbscan_sweep"
        / "cse_0_28"
        / "contrastive_cluster_labels.json",
        help="第一次聚类结果（含 labels=-1 噪声）",
    )
    p.add_argument(
        "--features-npy",
        type=Path,
        default=DATASET_ROOT / "output" / "dinov2_contrastive" / "features.npy",
        help="与第一次聚类一致的特征矩阵",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DATASET_ROOT / "output" / "dinov2_contrastive" / "refined_cse028",
        help="输出目录",
    )
    p.add_argument("--out-prefix", type=str, default="refined_")
    p.add_argument("--stage2-min-cluster-size", type=int, default=2)
    p.add_argument("--stage2-min-samples", type=int, default=1)
    p.add_argument("--stage2-cse", type=float, default=0.18)
    p.add_argument(
        "--micro-min",
        type=int,
        default=2,
        help="统计为「微簇」的最小人数（含）",
    )
    p.add_argument(
        "--micro-max",
        type=int,
        default=3,
        help="统计为「微簇」的最大人数（含）",
    )
    p.add_argument(
        "--allow-single-cluster",
        action="store_true",
        help="二次聚类允许整坨噪声并成单簇（一般不建议）",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    lab_path = args.cluster_labels.resolve()
    feat_path = args.features_npy.resolve()
    if not lab_path.is_file():
        print(f"缺少 {lab_path}", file=sys.stderr)
        return 1
    if not feat_path.is_file():
        print(f"缺少 {feat_path}", file=sys.stderr)
        return 1

    stage1 = json.loads(lab_path.read_text(encoding="utf-8"))
    rel_paths: list[str] = stage1["rel_paths"]
    image_root = stage1["image_root"]
    labels1 = [int(x) for x in stage1["labels"]]
    x_all = np.load(feat_path).astype(np.float32)
    if x_all.shape[0] != len(rel_paths):
        print("特征行数与 rel_paths 不一致", file=sys.stderr)
        return 1

    noise_idx = [i for i, lb in enumerate(labels1) if lb == -1]
    n_noise = len(noise_idx)
    if n_noise == 0:
        print("没有噪声点，直接复制原标签。")
        out_dir = args.out_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = args.out_prefix
        payload = dict(stage1)
        payload["refinement"] = {"skipped": True, "reason": "no_noise"}
        (out_dir / f"{prefix}cluster_labels.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return 0

    x_n = x_all[noise_idx]
    dist2 = cosine_distance_matrix(x_n)
    ms2 = args.stage2_min_samples if args.stage2_min_samples > 0 else None
    cl2 = hdbscan.HDBSCAN(
        metric="precomputed",
        min_cluster_size=args.stage2_min_cluster_size,
        min_samples=ms2,
        cluster_selection_epsilon=float(args.stage2_cse),
        allow_single_cluster=bool(args.allow_single_cluster),
    )
    sub_labels = cl2.fit_predict(dist2)

    max_kept = max((lb for lb in labels1 if lb != -1), default=-1)
    next_id = max_kept + 1

    # 二次非噪声：按子簇编号，整块赋同一新 id
    local_to_new: dict[int, int] = {}
    micro_final_ids: list[int] = []
    large_final_ids: list[int] = []
    sub_counts: Counter = Counter(sub_labels.tolist())
    for loc in sorted(k for k in sub_counts if k != -1):
        sz = sub_counts[loc]
        nid = next_id
        next_id += 1
        local_to_new[loc] = nid
        if args.micro_min <= sz <= args.micro_max:
            micro_final_ids.append(nid)
        else:
            large_final_ids.append(nid)

    singleton_final_ids: list[int] = []
    final_labels = list(labels1)
    for k, global_i in enumerate(noise_idx):
        loc = int(sub_labels[k])
        if loc == -1:
            sid = next_id
            next_id += 1
            singleton_final_ids.append(sid)
            final_labels[global_i] = sid
        else:
            final_labels[global_i] = local_to_new[loc]

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.out_prefix

    payload = {
        "image_root": image_root,
        "rel_paths": rel_paths,
        "labels": final_labels,
        "clusterer": "HDBSCAN_two_pass_noise_refine",
        "stage1": {
            "source_file": str(lab_path),
            "noise_count": n_noise,
        },
        "stage2_on_noise": {
            "min_cluster_size": args.stage2_min_cluster_size,
            "min_samples": ms2,
            "cluster_selection_epsilon": args.stage2_cse,
            "noise_feature_indices": noise_idx,
        },
        "refinement_legend": {
            "singleton_final_ids": sorted(singleton_final_ids),
            "micro_cluster_final_ids": sorted(micro_final_ids),
            "noise_subgroup_large_final_ids": sorted(large_final_ids),
            "micro_size_range": [args.micro_min, args.micro_max],
            "note": "singleton_final_ids 为二次 HDBSCAN 仍为噪声的点，每张单独成「单次个体」标签；"
            "micro_cluster_final_ids 为噪声内规模在 micro 范围内的子簇。",
        },
        "metric": "precomputed_cosine_distance",
        "features_file": str(feat_path),
    }

    (out_dir / f"{prefix}cluster_labels.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    groups = build_groups(final_labels, rel_paths)
    (out_dir / f"{prefix}individual_groups.json").write_text(
        json.dumps(groups, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    c = Counter(final_labels)
    n_fin_noise = int(c.get(-1, 0))
    lines = [
        "二次噪声挖掘 + 单次个体标记",
        f"样本数: {len(rel_paths)}",
        f"阶段1 噪声数: {n_noise}",
        f"阶段2 cse: {args.stage2_cse}, min_cluster_size: {args.stage2_min_cluster_size}",
        f"微簇定义（仅统计）: 规模 {args.micro_min}~{args.micro_max}",
        f"最终仍保留 label=-1 的数量: {n_fin_noise}",
        f"从噪声中新赋予的子簇数（>=2 人）: {len(local_to_new)}",
        f"  其中微簇 id 数: {len(micro_final_ids)}",
        f"  其中更大子簇 id 数: {len(large_final_ids)}",
        f"单次个体（独立标签）数: {len(singleton_final_ids)}",
        f"最终簇标签种数（含单次个体）: {len(set(final_labels))}",
    ]
    (out_dir / f"{prefix}聚类统计报告.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"已写入：{out_dir / (prefix + 'cluster_labels.json')}")
    print(f"单次个体标签数：{len(singleton_final_ids)}，微簇（新 id）：{len(micro_final_ids)}")
    print("缩略图：")
    print(
        f'  python scripts\\montage_clusters.py --work-dir "{out_dir}" --prefix "{prefix}"'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
