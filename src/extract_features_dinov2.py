"""
使用 DINOv2（torch.hub）从图像目录批量提取全局特征（CLS token），L2 归一化后保存。
默认读取数据集根下「灰度直方图均衡/」，输出到 output/dinov2_cluster/。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = SCRIPT_DIR.parent

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
SKIP_DIR_NAMES = {".git", "__pycache__"}

HUB_REPO = "facebookresearch/dinov2:main"

MODEL_ALIASES = {
    "vits14": "dinov2_vits14",
    "vitb14": "dinov2_vitb14",
    "vitl14": "dinov2_vitl14",
    "vitg14": "dinov2_vitg14",
}


def l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return (x / n).astype(np.float32)


def iter_images(root: Path) -> list[Path]:
    files: list[Path] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = p.relative_to(root)
        if any(part in SKIP_DIR_NAMES for part in rel.parts):
            continue
        files.append(p)
    return sorted(files, key=lambda x: x.as_posix().lower())


class ImagePathDataset(torch.utils.data.Dataset):
    def __init__(self, paths: list[Path], transform: transforms.Compose):
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        p = self.paths[i]
        img = Image.open(p).convert("RGB")
        return self.transform(img), str(p)


def build_transform(resize_short: int, crop_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(resize_short, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(crop_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


@torch.inference_mode()
def extract_features(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> np.ndarray:
    feats: list[torch.Tensor] = []
    for batch, _ in tqdm(loader, desc="DINOv2", file=sys.stdout):
        batch = batch.to(device, non_blocking=True)
        out = model.forward_features(batch)
        if isinstance(out, dict):
            x = out["x_norm_clstoken"]
        else:
            x = out
        feats.append(x.detach().float().cpu())
    return torch.cat(feats, dim=0).numpy()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DINOv2 特征提取")
    p.add_argument(
        "--image-root",
        type=Path,
        default=DATASET_ROOT / "灰度直方图均衡",
        help="图像根目录（默认：数据集/灰度直方图均衡）",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DATASET_ROOT / "output" / "dinov2_cluster",
        help="输出目录（features.npy、manifest.json）",
    )
    p.add_argument(
        "--model",
        type=str,
        default="vitb14",
        choices=sorted(MODEL_ALIASES.keys()),
        help="DINOv2 变体：vits14 / vitb14 / vitl14 / vitg14",
    )
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=0, help="Windows 建议 0")
    p.add_argument(
        "--crop-size",
        type=int,
        default=224,
        help="CenterCrop 边长；与官方 ImageNet 式预处理一致",
    )
    p.add_argument(
        "--resize-short",
        type=int,
        default=256,
        help="Resize 短边",
    )
    p.add_argument("--device", type=str, default="", help="cuda / cpu，默认自动")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    image_root: Path = args.image_root.resolve()
    if not image_root.is_dir():
        print(f"图像目录不存在：{image_root}", file=sys.stderr)
        return 1

    paths = iter_images(image_root)
    if not paths:
        print(f"未在 {image_root} 下找到图片。", file=sys.stderr)
        return 1

    device = torch.device(
        args.device
        if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    hub_name = MODEL_ALIASES[args.model]
    print(f"加载 {hub_name}（torch.hub，首次需联网）…")
    model = torch.hub.load(HUB_REPO, hub_name, pretrained=True, trust_repo=True)
    model.eval()
    model.to(device)

    tfm = build_transform(args.resize_short, args.crop_size)
    ds = ImagePathDataset(paths, tfm)
    loader = torch.utils.data.DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    raw = extract_features(model, loader, device)
    feat = l2_normalize_rows(raw)

    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "features.npy", feat)

    rel_paths = [p.relative_to(image_root).as_posix() for p in paths]
    manifest = {
        "image_root": str(image_root),
        "rel_paths": rel_paths,
        "model": hub_name,
        "hub_repo": HUB_REPO,
        "feature_dim": int(feat.shape[1]),
        "n_images": len(rel_paths),
        "crop_size": args.crop_size,
        "resize_short": args.resize_short,
        "l2_normalized": True,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"已保存：{out_dir / 'features.npy'}  shape={feat.shape}")
    print(f"已保存：{out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
