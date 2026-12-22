"""
从 manifest.json 的 rel_paths 中挖掘“连拍正样本对”。
规则：文件名去除括号序号（(1)、（2）等）后，若归一化键相同，则视为同一组；
在每组内按组合方式生成正对。
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_ROOT = SCRIPT_DIR.parent

_PAREN_RE = re.compile(r"\s*[\(（]\s*\d+\s*[\)）]")


def normalize_stem(stem: str) -> str:
    # 去掉诸如 "(1)"、"（2）" 的标记，保留其余信息（含“_脸0_0.xxx”）
    x = _PAREN_RE.sub("", stem)
    x = re.sub(r"\s+", " ", x).strip()
    return x.lower()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="从 manifest rel_paths 自动挖掘连拍正样本对")
    p.add_argument(
        "--manifest",
        type=Path,
        default=DATASET_ROOT / "output" / "dinov2_cluster" / "manifest.json",
        help="含 rel_paths 的 manifest.json",
    )
    p.add_argument(
        "--out-json",
        type=Path,
        default=DATASET_ROOT / "output" / "dinov2_cluster" / "positive_pairs.json",
        help="输出正样本对 JSON",
    )
    p.add_argument(
        "--min-group-size",
        type=int,
        default=2,
        help="至少几个样本才组成正对",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    man_path = args.manifest.resolve()
    if not man_path.is_file():
        print(f"manifest 不存在：{man_path}", file=sys.stderr)
        return 1

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    rel_paths: list[str] = manifest.get("rel_paths", [])
    if not rel_paths:
        print("manifest 中 rel_paths 为空。", file=sys.stderr)
        return 1

    groups: dict[str, list[str]] = defaultdict(list)
    for rp in rel_paths:
        stem = Path(rp).stem
        key = normalize_stem(stem)
        groups[key].append(rp)

    pair_list: list[list[str]] = []
    group_rows: list[dict[str, object]] = []
    for key, items in groups.items():
        uniq = sorted(set(items))
        if len(uniq) < args.min_group_size:
            continue
        combs = list(itertools.combinations(uniq, 2))
        for a, b in combs:
            pair_list.append([a, b])
        group_rows.append({"key": key, "n_items": len(uniq), "n_pairs": len(combs)})

    out = {
        "source_manifest": str(man_path),
        "n_images": len(rel_paths),
        "n_groups": len(group_rows),
        "n_pairs": len(pair_list),
        "pairs": pair_list,
        "groups": group_rows,
        "normalization": "remove parenthesis numbers like (1)/(2)/（1）",
    }
    out_path = args.out_json.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入：{out_path}")
    print(f"正对数量：{len(pair_list)}，成组数量：{len(group_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
