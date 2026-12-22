"""
读取 features.npy + manifest.json，在 L2 特征上构造余弦距离矩阵，用 HDBSCAN(metric=precomputed) 聚类。

HDBSCAN 中与 DBSCAN「eps」最接近、且可在同一距离尺度上扫描的是 **cluster_selection_epsilon**
（簇在层次合并时允许的最大间距阈值；越大通常簇越少、噪声越少）。

单次运行写 cluster_labels.json / individual_groups.json / 聚类统计报告.txt；
加 --sweep 时对 cluster_selection_epsilon 网格扫描，写 summary.csv / summary.md 及各档子目录。
"""
from __future__ import annotations

import argparse
import csv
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
        key = str(int(lab))
        groups.setdefault(key, []).append(rp)
    return groups


def stats_row(labels: np.ndarray, n_samples: int) -> tuple[int, int, float, int]:
    c = Counter(labels.tolist())
    n_noise = int(c.get(-1, 0))
    cluster_ids = [k for k in c if k != -1]
    n_clusters = len(cluster_ids)
    sizes = [c[k] for k in cluster_ids] if cluster_ids else []
    max_size = max(sizes) if sizes else 0
    noise_ratio = n_noise / max(n_samples, 1)
    return n_clusters, n_noise, noise_ratio, max_size


def write_stats_report(
    path: Path,
    labels: np.ndarray,
    cluster_selection_epsilon: float,
    min_cluster_size: int,
    min_samples: int | None,
    n_samples: int,
) -> None:
    c = Counter(labels.tolist())
    n_noise = int(c.get(-1, 0))
    cluster_ids = sorted(k for k in c if k != -1)
    n_clusters = len(cluster_ids)
    sizes = [c[k] for k in cluster_ids] if cluster_ids else [0]
    max_size = max(sizes) if sizes else 0

    lines = [
        "HDBSCAN 聚类统计（余弦距离 precomputed，特征已 L2）",
        f"样本数: {n_samples}",
        f"cluster_selection_epsilon: {cluster_selection_epsilon}",
        f"min_cluster_size: {min_cluster_size}",
        f"min_samples: {min_samples if min_samples is not None else '默认（库）'}",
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


def cse_tag(cse: float) -> str:
    s = f"{cse:.4f}".rstrip("0").rstrip(".")
    return "cse_" + s.replace(".", "_")


def write_run_outputs(
    work_out: Path,
    prefix: str,
    rel_paths: list[str],
    image_root: str,
    feature_backend: str,
    feat_path: Path,
    labels: np.ndarray,
    cluster_selection_epsilon: float,
    min_cluster_size: int,
    min_samples: int | None,
) -> None:
    work_out.mkdir(parents=True, exist_ok=True)
    labels_list = [int(v) for v in labels.tolist()]
    cluster_payload = {
        "image_root": image_root,
        "rel_paths": rel_paths,
        "labels": labels_list,
        "cluster_selection_epsilon": cluster_selection_epsilon,
        "min_cluster_size": min_cluster_size,
        "min_samples": min_samples,
        "metric": "precomputed_cosine_distance",
        "distance_definition": "d = 1 - cos_sim, clipped to [0, 2]",
        "clusterer": "HDBSCAN",
        "feature_backend": feature_backend,
        "features_file": str(feat_path),
    }
    labels_path = work_out / f"{prefix}cluster_labels.json"
    groups_path = work_out / f"{prefix}individual_groups.json"
    report_path = work_out / f"{prefix}聚类统计报告.txt"

    labels_path.write_text(
        json.dumps(cluster_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    groups = build_groups(labels_list, rel_paths)
    groups_path.write_text(json.dumps(groups, ensure_ascii=False, indent=2), encoding="utf-8")
    write_stats_report(
        report_path,
        labels,
        cluster_selection_epsilon,
        min_cluster_size,
        min_samples,
        len(rel_paths),
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HDBSCAN + 余弦距离矩阵（可扫 cluster_selection_epsilon）")
    p.add_argument(
        "--work-dir",
        type=Path,
        default=DATASET_ROOT / "output" / "dinov2_cluster",
        help="含 features.npy 与 manifest.json 的目录",
    )
    p.add_argument(
        "--cluster-selection-epsilon",
        type=float,
        default=0.0,
        help="对应层次选簇的间距阈值（与 DBSCAN 的 eps 同量纲：余弦距离）；0 表示纯层次默认",
    )
    p.add_argument("--min-cluster-size", type=int, default=2)
    p.add_argument(
        "--min-samples",
        type=int,
        default=0,
        help="HDBSCAN 的 min_samples；0 表示交给库默认（通常与 min_cluster_size 相关）",
    )
    p.add_argument(
        "--out-prefix",
        type=str,
        default="hdbscan_",
        help="单次模式输出文件名前缀；扫参时子目录内仍加此前缀（可设为空）",
    )
    p.add_argument(
        "--sweep",
        action="store_true",
        help="扫描 cluster_selection-epsilon（与 --sweep-start/end/step 配合）",
    )
    p.add_argument("--sweep-start", type=float, default=0.0)
    p.add_argument("--sweep-end", type=float, default=0.30)
    p.add_argument("--sweep-step", type=float, default=0.02)
    p.add_argument(
        "--sweep-subdir",
        type=str,
        default="hdbscan_sweep",
        help="扫参结果放在 work-dir 下该子目录中",
    )
    p.add_argument(
        "--allow-single-cluster",
        action="store_true",
        help="允许整数据集并成单簇（一般个体识别不建议开）",
    )
    return p.parse_args()


def frange(start: float, end: float, step: float) -> list[float]:
    if step <= 0:
        raise ValueError("sweep-step 须为正")
    out: list[float] = []
    x = start
    while x <= end + 1e-9:
        out.append(round(x, 8))
        x += step
    return out


def main() -> int:
    args = parse_args()
    work: Path = args.work_dir.resolve()
    feat_path = work / "features.npy"
    man_path = work / "manifest.json"
    if not feat_path.is_file() or not man_path.is_file():
        print(
            f"缺少 {feat_path.name} 或 {man_path.name}，请先运行 extract_features_dinov2.py",
            file=sys.stderr,
        )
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

    print(f"计算余弦距离矩阵 N={x.shape[0]} …")
    dist = cosine_distance_matrix(x)

    min_samples = args.min_samples if args.min_samples > 0 else None

    def fit(cse: float) -> np.ndarray:
        cl = hdbscan.HDBSCAN(
            metric="precomputed",
            min_cluster_size=args.min_cluster_size,
            min_samples=min_samples,
            cluster_selection_epsilon=float(cse),
            allow_single_cluster=bool(args.allow_single_cluster),
        )
        return cl.fit_predict(dist)

    prefix = args.out_prefix

    if args.sweep:
        sweep_root = work / args.sweep_subdir
        sweep_root.mkdir(parents=True, exist_ok=True)
        epsilons = frange(args.sweep_start, args.sweep_end, args.sweep_step)
        rows: list[dict[str, object]] = []

        for cse in epsilons:
            labels = fit(cse)
            n_cl, n_n, nr, mx = stats_row(labels, len(rel_paths))
            tag = cse_tag(cse)
            sub = sweep_root / tag
            write_run_outputs(
                sub,
                prefix,
                rel_paths,
                image_root,
                feature_backend,
                feat_path,
                labels,
                cse,
                args.min_cluster_size,
                min_samples,
            )
            rows.append(
                {
                    "cluster_selection_epsilon": cse,
                    "n_clusters": n_cl,
                    "n_noise": n_n,
                    "noise_ratio": round(nr, 6),
                    "max_cluster_size": mx,
                    "out_subdir": str(sub.relative_to(work)),
                }
            )
            print(f"  cse={cse:g} -> 簇={n_cl}, 噪声={n_n}, 最大簇={mx}")

        csv_path = sweep_root / "summary.csv"
        md_path = sweep_root / "summary.md"
        fieldnames = [
            "cluster_selection_epsilon",
            "n_clusters",
            "n_noise",
            "noise_ratio",
            "max_cluster_size",
            "out_subdir",
        ]
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

        md_lines = [
            "# HDBSCAN cluster_selection_epsilon 扫描汇总",
            "",
            "距离：预计算余弦距离 \\(d = 1 - \\cos\\)，clip 到 [0,2]。",
            f"固定：`min_cluster_size={args.min_cluster_size}`, `min_samples={min_samples if min_samples is not None else '默认'}`。",
            "",
            "| cluster_selection_epsilon | 簇数 | 噪声数 | 噪声比例 | 最大簇 | 输出子目录 |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
        for r in rows:
            md_lines.append(
                f"| {r['cluster_selection_epsilon']} | {r['n_clusters']} | {r['n_noise']} | "
                f"{r['noise_ratio']} | {r['max_cluster_size']} | `{r['out_subdir']}` |"
            )
        md_lines += [
            "",
            "请结合噪声比例、簇数与最大簇，选一档后在对应子目录用 `montage_clusters.py --work-dir ...` 看缩略图。",
        ]
        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        print(f"扫参完成：{csv_path}")
        print(f"Markdown：{md_path}")
        return 0

    labels = fit(args.cluster_selection_epsilon)
    write_run_outputs(
        work,
        prefix,
        rel_paths,
        image_root,
        feature_backend,
        feat_path,
        labels,
        args.cluster_selection_epsilon,
        args.min_cluster_size,
        min_samples,
    )
    n_cl, n_n, _, mx = stats_row(labels, len(rel_paths))
    print(
        f"已写入 {prefix}cluster_labels.json 等（cse={args.cluster_selection_epsilon}, "
        f"簇={n_cl}, 噪声={n_n}, 最大簇={mx}）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
