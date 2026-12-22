"""
将特征矩阵降到 2D（t-SNE 或 UMAP），按聚类标签着色，输出 PNG。
用于直观观察簇间分离度（如 refined 后 133 类标签）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelEncoder

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = SCRIPT_DIR.parent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="t-SNE / UMAP 2D 可视化（按聚类标签着色）")
    p.add_argument(
        "--features-npy",
        type=Path,
        default=DATASET_ROOT / "output" / "dinov2_contrastive" / "features.npy",
    )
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
        "--method",
        choices=("tsne", "umap"),
        default="tsne",
    )
    p.add_argument("--out", type=Path, default=None, help="输出 PNG，默认同目录 viz_refined_tsne.png")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--perplexity", type=float, default=30.0, help="t-SNE perplexity，宜 < n_samples")
    p.add_argument("--tsne-max-iter", type=int, default=1000)
    p.add_argument(
        "--umap-neighbors",
        type=int,
        default=15,
        help="UMAP n_neighbors",
    )
    p.add_argument("--umap-min-dist", type=float, default=0.1)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--point-size", type=float, default=12.0)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    feat_path = args.features_npy.resolve()
    lab_path = args.cluster_labels.resolve()
    if not feat_path.is_file():
        print(f"缺少 {feat_path}", file=sys.stderr)
        return 1
    if not lab_path.is_file():
        print(f"缺少 {lab_path}", file=sys.stderr)
        return 1

    x = np.load(feat_path).astype(np.float64)
    meta = json.loads(lab_path.read_text(encoding="utf-8"))
    labels = np.array([int(v) for v in meta["labels"]], dtype=np.int64)
    if x.shape[0] != labels.shape[0]:
        print("特征行数与 labels 长度不一致", file=sys.stderr)
        return 1

    n = x.shape[0]
    perplexity = min(args.perplexity, max(2, (n - 1) // 3))

    if args.method == "tsne":
        print(f"t-SNE: n={n}, dim={x.shape[1]}, perplexity={perplexity} …")
        reducer = TSNE(
            n_components=2,
            perplexity=perplexity,
            random_state=args.seed,
            max_iter=args.tsne_max_iter,
            init="pca",
            learning_rate="auto",
        )
        xy = reducer.fit_transform(x)
    else:
        try:
            import umap
        except ImportError:
            print("UMAP 需要: pip install umap-learn", file=sys.stderr)
            return 1
        print(f"UMAP: n={n}, dim={x.shape[1]}, n_neighbors={args.umap_neighbors} …")
        red = umap.UMAP(
            n_components=2,
            n_neighbors=min(args.umap_neighbors, max(2, n - 1)),
            min_dist=args.umap_min_dist,
            random_state=args.seed,
            metric="cosine",
        )
        xy = red.fit_transform(x)

    enc = LabelEncoder()
    color_idx = enc.fit_transform(labels)
    n_classes = len(enc.classes_)
    try:
        hsv_cm = mpl.colormaps["hsv"]
    except AttributeError:
        hsv_cm = plt.cm.hsv
    colors = hsv_cm(np.linspace(0, 1, max(n_classes, 1), endpoint=False))
    cmap = ListedColormap(colors)

    fig, ax = plt.subplots(figsize=(14, 12), dpi=args.dpi)
    sc = ax.scatter(
        xy[:, 0],
        xy[:, 1],
        c=color_idx,
        cmap=cmap,
        s=args.point_size,
        alpha=0.85,
        linewidths=0,
        rasterized=True,
    )
    ax.set_title(
        f"{args.method.upper()}  |  n={n}, labels={n_classes}  |  {lab_path.name}",
        fontsize=11,
    )
    ax.set_xlabel("dim-1")
    ax.set_ylabel("dim-2")
    cbar = plt.colorbar(sc, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("label index (LabelEncoder 顺序)")

    out = args.out
    if out is None:
        out = lab_path.parent / f"viz_refined_{args.method}.png"
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"已保存：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
