"""
读取聚类结果，为每个簇生成缩略图拼图（montage）+ index.html，便于浏览器逐簇查看。
依赖 cluster_labels.json（取 image_root）与 individual_groups.json。
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from html import escape
from pathlib import Path

from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = SCRIPT_DIR.parent


def sort_cluster_ids(keys: list[str]) -> list[str]:
    rest = sorted((k for k in keys if k != "-1"), key=int)
    if "-1" in keys:
        rest.append("-1")
    return rest


def pad_square_thumb(im: Image.Image, size: int) -> Image.Image:
    im = im.convert("RGB")
    im.thumbnail((size, size), Image.Resampling.LANCZOS)
    w, h = im.size
    canvas = Image.new("RGB", (size, size), (48, 48, 48))
    canvas.paste(im, ((size - w) // 2, (size - h) // 2))
    return canvas


def load_image_root(work_dir: Path, prefix: str) -> Path:
    labels_path = work_dir / f"{prefix}cluster_labels.json"
    if not labels_path.is_file():
        raise FileNotFoundError(f"缺少 {labels_path}")
    data = json.loads(labels_path.read_text(encoding="utf-8"))
    root = data.get("image_root")
    if not root:
        raise ValueError("cluster_labels.json 中无 image_root")
    return Path(root).resolve()


def make_montage(
    image_paths: list[Path],
    cell: int,
    ncol: int,
    pad: int = 2,
    bg: tuple[int, int, int] = (32, 32, 32),
) -> Image.Image:
    thumbs: list[Image.Image] = []
    for p in image_paths:
        try:
            thumbs.append(pad_square_thumb(Image.open(p), cell))
        except OSError:
            ph = Image.new("RGB", (cell, cell), (80, 0, 0))
            thumbs.append(ph)

    n = len(thumbs)
    if n == 0:
        return Image.new("RGB", (cell, cell), bg)

    nrow = (n + ncol - 1) // ncol
    w = ncol * (cell + pad) + pad
    h = nrow * (cell + pad) + pad
    canvas = Image.new("RGB", (w, h), bg)
    for i, t in enumerate(thumbs):
        r, c = divmod(i, ncol)
        x = pad + c * (cell + pad)
        y = pad + r * (cell + pad)
        canvas.paste(t, (x, y))
    return canvas


def maybe_sample(paths: list[str], max_n: int, seed: int | None) -> list[str]:
    if max_n <= 0 or len(paths) <= max_n:
        return paths
    rng = random.Random(seed)
    return rng.sample(paths, max_n)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="簇缩略图拼图 + index.html")
    p.add_argument(
        "--work-dir",
        type=Path,
        default=DATASET_ROOT / "output" / "dinov2_cluster",
        help="含 cluster_labels.json、individual_groups.json 的目录",
    )
    p.add_argument(
        "--prefix",
        type=str,
        default="",
        help="与聚类脚本 --out-prefix 一致，例如 eps018_",
    )
    p.add_argument(
        "--out-subdir",
        type=str,
        default="cluster_montages",
        help="在 work-dir 下创建的子目录名",
    )
    p.add_argument("--thumb", type=int, default=96, help="每格缩略图边长（像素）")
    p.add_argument("--cols", type=int, default=12, help="每行格数")
    p.add_argument(
        "--max-per-cluster",
        type=int,
        default=0,
        help="每簇最多拼几张，0 表示全量",
    )
    p.add_argument("--sample-seed", type=int, default=42, help="抽样随机种子")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    work: Path = args.work_dir.resolve()
    prefix = args.prefix
    groups_path = work / f"{prefix}individual_groups.json"
    if not groups_path.is_file():
        print(f"缺少 {groups_path}", file=sys.stderr)
        return 1

    try:
        image_root = load_image_root(work, prefix)
    except (FileNotFoundError, ValueError) as e:
        print(str(e), file=sys.stderr)
        return 1

    if not image_root.is_dir():
        print(f"image_root 不是目录：{image_root}", file=sys.stderr)
        return 1

    groups: dict[str, list[str]] = json.loads(groups_path.read_text(encoding="utf-8"))
    out_base = work / args.out_subdir
    montage_dir = out_base / "montages"
    montage_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((work / f"{prefix}cluster_labels.json").read_text(encoding="utf-8"))
    singleton_ids = {
        str(x)
        for x in meta.get("refinement_legend", {}).get("singleton_final_ids", [])
    }
    meta_bits: list[str] = [f"image_root: {escape(str(image_root))}"]
    for key in (
        "clusterer",
        "cluster_selection_epsilon",
        "min_cluster_size",
        "eps",
        "min_samples",
    ):
        if key not in meta:
            continue
        val = meta[key]
        if val is None or val == "":
            continue
        meta_bits.append(f"{key}={escape(str(val))}")

    sections: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="zh-CN">',
        "<head>",
        '<meta charset="utf-8"/>',
        "<title>簇缩略图浏览</title>",
        "<style>body{font-family:sans-serif;margin:16px;background:#1a1a1a;color:#eee;}"
        "h2{margin-top:2em;border-bottom:1px solid #444;padding-bottom:6px;}"
        "img{max-width:100%;height:auto;border:1px solid #444;border-radius:4px;}"
        ".meta{color:#888;font-size:14px;margin-bottom:8px;}</style>",
        "</head><body>",
        f"<h1>簇缩略图</h1>",
        f'<p class="meta">{"<br/>".join(meta_bits)}</p>',
    ]

    for cid in sort_cluster_ids(list(groups.keys())):
        rels = groups[cid]
        rels = maybe_sample(rels, args.max_per_cluster, args.sample_seed)
        abs_paths = [image_root / rp for rp in rels]
        if cid == "-1":
            title = "噪声 (label=-1)"
        elif cid in singleton_ids:
            title = f"单次个体 (标签 {cid})"
        else:
            title = f"簇 {cid}"
        fname = f"cluster_{cid}.png"
        mpath = montage_dir / fname
        montage = make_montage(abs_paths, args.thumb, args.cols)
        montage.save(mpath, optimize=True)

        rel_img = f"montages/{fname}"
        sections.append(f"<h2>{escape(title)}（{len(rels)} 张）</h2>")
        sections.append(f'<p><img src="{escape(rel_img)}" alt="{escape(title)}"/></p>')

    sections.append("</body></html>")
    index_path = out_base / "index.html"
    index_path.write_text("\n".join(sections), encoding="utf-8")

    print(f"已生成 {len(groups)} 个拼图，目录：{out_base}")
    print(f"用浏览器打开：{index_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
