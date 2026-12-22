"""
在已有 DINOv2 特征上训练 2 层 MLP 投影头（InfoNCE），
利用 mine_burst_pairs.py 产出的正样本对做对比学习，然后导出新特征。

输出目录默认：output/dinov2_contrastive/
- features.npy
- manifest.json
- train_log.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = SCRIPT_DIR.parent


def l2_normalize_rows(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return (x / n).astype(np.float32)


class Projector(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="DINOv2 特征 + 连拍正对 + InfoNCE 投影头训练")
    p.add_argument(
        "--work-dir",
        type=Path,
        default=DATASET_ROOT / "output" / "dinov2_cluster",
        help="含 features.npy 与 manifest.json 的目录",
    )
    p.add_argument(
        "--pairs-json",
        type=Path,
        default=DATASET_ROOT / "output" / "dinov2_cluster" / "positive_pairs.json",
        help="mine_burst_pairs.py 输出文件",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=DATASET_ROOT / "output" / "dinov2_contrastive",
        help="导出新特征目录",
    )
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--hidden-dim", type=int, default=512)
    p.add_argument("--proj-dim", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="", help="cuda/cpu，默认自动")
    p.add_argument(
        "--save-features-from",
        choices=("backbone", "projector"),
        default="projector",
        help="导出哪层向量：backbone=原特征，projector=投影后特征（推荐）",
    )
    return p.parse_args()


def info_nce_symmetric(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    logits = (z1 @ z2.t()) / temperature
    labels = torch.arange(z1.shape[0], device=z1.device)
    loss12 = F.cross_entropy(logits, labels)
    loss21 = F.cross_entropy(logits.t(), labels)
    return 0.5 * (loss12 + loss21)


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    work = args.work_dir.resolve()
    feat_path = work / "features.npy"
    man_path = work / "manifest.json"
    if not feat_path.is_file() or not man_path.is_file():
        print(f"缺少 {feat_path} 或 {man_path}", file=sys.stderr)
        return 1

    pairs_path = args.pairs_json.resolve()
    if not pairs_path.is_file():
        print(f"缺少正对文件：{pairs_path}，请先运行 mine_burst_pairs.py", file=sys.stderr)
        return 1

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    rel_paths: list[str] = manifest["rel_paths"]
    x_np = np.load(feat_path).astype(np.float32)
    if x_np.shape[0] != len(rel_paths):
        print("features 与 rel_paths 行数不一致", file=sys.stderr)
        return 1

    pair_data = json.loads(pairs_path.read_text(encoding="utf-8"))
    pairs_raw: list[list[str]] = pair_data.get("pairs", [])
    if not pairs_raw:
        print("正对为空，无法训练。", file=sys.stderr)
        return 1

    path_to_idx = {rp: i for i, rp in enumerate(rel_paths)}
    pair_idx: list[tuple[int, int]] = []
    dropped = 0
    for a, b in pairs_raw:
        ia = path_to_idx.get(a)
        ib = path_to_idx.get(b)
        if ia is None or ib is None:
            dropped += 1
            continue
        if ia == ib:
            continue
        pair_idx.append((ia, ib))
    if not pair_idx:
        print("正对映射后为空（路径可能不匹配）。", file=sys.stderr)
        return 1

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    x = torch.from_numpy(l2_normalize_rows(x_np)).to(device)

    in_dim = x.shape[1]
    model = Projector(in_dim=in_dim, hidden_dim=args.hidden_dim, out_dim=args.proj_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    n_pairs = len(pair_idx)
    batch_size = min(args.batch_size, n_pairs)
    steps_per_epoch = max(1, math.ceil(n_pairs / batch_size))

    log_rows: list[dict[str, float]] = []
    for ep in range(1, args.epochs + 1):
        random.shuffle(pair_idx)
        total_loss = 0.0
        model.train()
        for s in range(0, n_pairs, batch_size):
            batch = pair_idx[s : s + batch_size]
            ia = torch.tensor([p[0] for p in batch], dtype=torch.long, device=device)
            ib = torch.tensor([p[1] for p in batch], dtype=torch.long, device=device)
            z1 = model(x[ia])
            z2 = model(x[ib])
            loss = info_nce_symmetric(z1, z2, temperature=args.temperature)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total_loss += float(loss.item())
        avg_loss = total_loss / steps_per_epoch
        if ep == 1 or ep % 20 == 0 or ep == args.epochs:
            print(f"epoch {ep:4d}/{args.epochs}  loss={avg_loss:.4f}")
        log_rows.append({"epoch": ep, "loss": avg_loss})

    model.eval()
    with torch.no_grad():
        if args.save_features_from == "projector":
            out_feat = model(x).detach().cpu().numpy().astype(np.float32)
            out_feat = l2_normalize_rows(out_feat)
            out_model_name = f"{manifest.get('model', 'dinov2')}_mlp_infonce"
        else:
            out_feat = l2_normalize_rows(x_np)
            out_model_name = f"{manifest.get('model', 'dinov2')}_backbone_passthrough"

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "features.npy", out_feat)
    out_manifest = dict(manifest)
    out_manifest.update(
        {
            "model": out_model_name,
            "feature_dim": int(out_feat.shape[1]),
            "source_features": str(feat_path),
            "contrastive_pairs": str(pairs_path),
            "contrastive_pairs_used": len(pair_idx),
            "contrastive_pairs_dropped": dropped,
            "training": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "temperature": args.temperature,
                "hidden_dim": args.hidden_dim,
                "proj_dim": args.proj_dim,
                "save_features_from": args.save_features_from,
            },
        }
    )
    (out_dir / "manifest.json").write_text(json.dumps(out_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    train_log = {
        "n_images": len(rel_paths),
        "n_pairs_raw": len(pairs_raw),
        "n_pairs_used": len(pair_idx),
        "n_pairs_dropped": dropped,
        "log": log_rows,
    }
    (out_dir / "train_log.json").write_text(json.dumps(train_log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已保存：{out_dir / 'features.npy'}  shape={out_feat.shape}")
    print(f"已保存：{out_dir / 'manifest.json'}")
    print(f"已保存：{out_dir / 'train_log.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
