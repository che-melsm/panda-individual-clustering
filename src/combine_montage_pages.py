"""
将两个已生成的 cluster_montages/index.html 合并为一个页面（上下分节），
并重写 <img src="montages/..."> 为相对合并文件的正确路径。
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = SCRIPT_DIR.parent


def extract_body_content(html: str) -> str:
    m = re.search(r"<body[^>]*>(.*)</body>", html, re.DOTALL | re.IGNORECASE)
    if not m:
        raise ValueError("未找到 <body>")
    return m.group(1).strip()


def rewrite_img_src(fragment: str, montages_url_prefix: str) -> str:
    """montages/cluster_x.png -> prefix + cluster_x.png"""
    return fragment.replace('src="montages/', f'src="{montages_url_prefix}')


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="合并两次聚类缩略图浏览页")
    p.add_argument(
        "--stage1-index",
        type=Path,
        default=DATASET_ROOT
        / "output"
        / "dinov2_contrastive"
        / "hdbscan_sweep"
        / "cse_0_28"
        / "cluster_montages"
        / "index.html",
    )
    p.add_argument(
        "--stage2-index",
        type=Path,
        default=DATASET_ROOT
        / "output"
        / "dinov2_contrastive"
        / "refined_cse028"
        / "cluster_montages"
        / "index.html",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=DATASET_ROOT
        / "output"
        / "dinov2_contrastive"
        / "combined_montages"
        / "index.html",
    )
    p.add_argument(
        "--title1",
        type=str,
        default="第一次聚类（对比学习特征 + HDBSCAN，cse=0.28）",
    )
    p.add_argument(
        "--title2",
        type=str,
        default="第二次（仅对噪声二次 HDBSCAN + 单次个体标记）",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    p1 = args.stage1_index.resolve()
    p2 = args.stage2_index.resolve()
    if not p1.is_file() or not p2.is_file():
        print(f"缺少 index：{p1} 或 {p2}", file=sys.stderr)
        return 1

    # 合并页所在目录到各 montages 子目录的相对 URL（POSIX 风格供浏览器）
    out_path = args.out.resolve()
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    montage1_dir = p1.parent / "montages"
    montage2_dir = p2.parent / "montages"
    rel1 = relpath_posix(montage1_dir, out_dir)
    rel2 = relpath_posix(montage2_dir, out_dir)
    if not rel1.endswith("/"):
        rel1 += "/"
    if not rel2.endswith("/"):
        rel2 += "/"

    html1 = p1.read_text(encoding="utf-8")
    html2 = p2.read_text(encoding="utf-8")
    body1 = rewrite_img_src(extract_body_content(html1), rel1)
    body2 = rewrite_img_src(extract_body_content(html2), rel2)

    # 去掉各段里原来的顶栏 h1，改由本节标题代替
    body1 = re.sub(r"<h1>.*?</h1>\s*", "", body1, count=1, flags=re.DOTALL)
    body2 = re.sub(r"<h1>.*?</h1>\s*", "", body2, count=1, flags=re.DOTALL)

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>两次聚类缩略图对照</title>
<style>
body{{font-family:sans-serif;margin:16px;background:#1a1a1a;color:#eee;}}
h1{{margin-top:0.5em;color:#ddd;}}
h2{{margin-top:2em;border-bottom:1px solid #444;padding-bottom:6px;}}
h3.section{{margin-top:3em;padding:12px;background:#2a2a2a;border-left:4px solid #6af;}}
img{{max-width:100%;height:auto;border:1px solid #444;border-radius:4px;}}
.meta{{color:#888;font-size:14px;margin-bottom:8px;}}
hr.split{{border:0;border-top:1px solid #444;margin:48px 0;}}
</style>
</head>
<body>
<h1>两次聚类缩略图对照</h1>
<p class="meta">上：{args.title1}<br/>下：{args.title2}</p>

<h3 class="section">{args.title1}</h3>
{body1}

<hr class="split"/>

<h3 class="section">{args.title2}</h3>
{body2}
</body>
</html>
"""
    out_path.write_text(page, encoding="utf-8")
    print(f"已写入：{out_path}")
    return 0


def relpath_posix(target: Path, start: Path) -> str:
    """从 start 目录到 target 目录的相对路径（POSIX 斜杠）。"""
    t = target.resolve().parts
    s = start.resolve().parts
    i = 0
    while i < len(t) and i < len(s) and t[i].lower() == s[i].lower():
        i += 1
    up = len(s) - i
    return "/".join([".."] * up + list(t[i:]))


if __name__ == "__main__":
    raise SystemExit(main())
