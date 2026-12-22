"""
批量：灰度化 + 直方图均衡（8 位灰度，cv2.equalizeHist）。
输出到 --out-dir，不修改原图。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

SKIP_DIR_NAMES = {
    "scripts", "src", "tests", "docs", "results", "configs",
    "output", "work", "灰度直方图均衡", ".git", "__pycache__",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}


def imread_unicode(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    return img


def imwrite_unicode(path: Path, img: np.ndarray) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".jpg"
    if ext == ".jpg":
        ext = ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def to_bgr_uint8(img: np.ndarray) -> np.ndarray | None:
    if img is None:
        return None
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.ndim == 3 and img.shape[2] == 3:
        return img
    return None


def process_image(path: Path, out_path: Path) -> tuple[bool, str]:
    raw = imread_unicode(path)
    bgr = to_bgr_uint8(raw)
    if bgr is None:
        return False, "无法解码或通道数不支持"

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    eq = cv2.equalizeHist(gray)

    if not imwrite_unicode(out_path, eq):
        return False, "写入失败"
    return True, ""


def iter_image_files(root: Path):
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        parts = set(p.relative_to(root).parts)
        if parts & SKIP_DIR_NAMES:
            continue
        try:
            rel_parts = p.relative_to(root).parts
        except ValueError:
            continue
        if rel_parts[0] in SKIP_DIR_NAMES:
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        yield p


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="批量灰度化 + 直方图均衡（不修改原图）")
    p.add_argument("--image-root", type=Path, required=True, help="授权使用的脸部裁剪图目录")
    p.add_argument("--out-dir", type=Path, default=None, help="输出目录；默认 <image-root>_histeq")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = args.image_root.resolve()
    if not root.is_dir():
        print(f"输入目录不存在：{root}", file=sys.stderr)
        return 1
    out_root = (args.out_dir or (root.parent / f"{root.name}_histeq")).resolve()
    if out_root == root:
        print("--out-dir 不能与 --image-root 相同，避免覆盖原图", file=sys.stderr)
        return 1
    out_root.mkdir(parents=True, exist_ok=True)

    files = sorted(iter_image_files(root))
    if not files:
        print("未找到图片文件。", file=sys.stderr)
        return 1

    ok_n = 0
    fail: list[tuple[Path, str]] = []
    for src in files:
        rel = src.relative_to(root)
        out_path = out_root / rel
        ok, msg = process_image(src, out_path)
        if ok:
            ok_n += 1
        else:
            fail.append((src, msg))

    print(f"完成：成功 {ok_n} / {len(files)}，输出目录：{out_root}")
    for p, m in fail[:20]:
        print(f"  失败 {p.name}: {m}", file=sys.stderr)
    if len(fail) > 20:
        print(f"  ... 另有 {len(fail) - 20} 个失败", file=sys.stderr)
    return 0 if not fail else 2


if __name__ == "__main__":
    raise SystemExit(main())
