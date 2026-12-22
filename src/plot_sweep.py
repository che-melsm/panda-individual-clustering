"""Plot the HDBSCAN cluster_selection_epsilon trade-off from a sweep CSV."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=Path("results/cse_sweep_contrastive.csv"))
    p.add_argument("--out", type=Path, default=Path("docs/figures/cse_tradeoff.png"))
    p.add_argument("--title", default="Contrastive features: HDBSCAN cse sweep")
    args = p.parse_args()
    rows = list(csv.DictReader(args.csv.open(encoding="utf-8-sig")))
    eps = [float(r["cluster_selection_epsilon"]) for r in rows]
    noise = [100.0 * float(r["noise_ratio"]) for r in rows]
    max_size = [int(r["max_cluster_size"]) for r in rows]

    fig, ax1 = plt.subplots(figsize=(8.2, 4.4), dpi=160)
    ax2 = ax1.twinx()
    ax1.plot(eps, noise, color="#2563eb", marker="o", markersize=3.6, linewidth=1.8, label="noise ratio (%)")
    ax2.plot(eps, max_size, color="#dc2626", marker="s", markersize=3.6, linewidth=1.8, label="max cluster size")
    ax1.set_xlabel("cluster_selection_epsilon (cse)")
    ax1.set_ylabel("noise ratio (%)", color="#2563eb")
    ax2.set_ylabel("max cluster size", color="#dc2626")
    ax1.set_title(args.title)
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.tick_params(axis="y", colors="#2563eb")
    ax2.tick_params(axis="y", colors="#dc2626")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [line.get_label() for line in lines], loc="center right", frameon=False)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
