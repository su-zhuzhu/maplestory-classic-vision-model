# -*- coding: utf-8 -*-
"""
pick_diverse_frames.py —— 从 raw 目录里挑出画面差距最大的 N 张图片，复制到指定目录。

做法：
  * 递归扫描 raw 下所有 png（跳过 raw/bad）；
  * 每张图压缩成 64x32 缩略图 + HSV 颜色直方图作为特征；
  * 先用“最接近平均画面的图”做起点，再贪心最远点采样（每次选与已选图片最不相似的一张），
    让选出的图片尽量覆盖不同场景；
  * 复制（不移动）原图到输出目录，保留原文件名。

用法（项目根目录下）：
    python scripts/pick_diverse_frames.py <输出目录> [--count N]
例如：
    python scripts/pick_diverse_frames.py raw/picked --count=100
不传 --count 时使用下方默认 COUNT。
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "raw"
COUNT = 50          # 默认挑选数量
THUMB_W, THUMB_H = 64, 32


def extract_feature(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_REDUCED_COLOR_4)
    if img is None:
        return None
    thumb = cv2.resize(img, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
    thumb_f = thumb.astype(np.float32).reshape(-1) / 255.0

    hsv = cv2.cvtColor(thumb, cv2.COLOR_BGR2HSV)
    hist_parts = []
    for ch, bins, rng in ((0, 16, (0, 180)), (1, 8, (0, 256)), (2, 8, (0, 256))):
        h = cv2.calcHist([hsv], [ch], None, [bins], list(rng)).reshape(-1)
        h = h / (h.sum() + 1e-6)
        hist_parts.append(h)
    hist_f = np.concatenate(hist_parts).astype(np.float32) * 0.5
    return np.concatenate([thumb_f, hist_f])


def pick_diverse(feats: np.ndarray, count: int) -> list[int]:
    """贪心最远点采样，返回被选中图片的下标（按选中顺序）。"""
    n = feats.shape[0]
    count = min(count, n)
    mean = feats.mean(axis=0)
    first = int(np.argmin(np.linalg.norm(feats - mean, axis=1)))
    selected = [first]
    min_dist = np.linalg.norm(feats - feats[first], axis=1)

    while len(selected) < count:
        idx = int(np.argmax(min_dist))
        selected.append(idx)
        d = np.linalg.norm(feats - feats[idx], axis=1)
        min_dist = np.minimum(min_dist, d)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="从 raw 目录挑选画面差距最大的 N 张图片到指定目录")
    parser.add_argument("out_dir", help="输出目录（相对项目根目录或绝对路径）")
    parser.add_argument("--count", type=int, default=COUNT, help=f"挑选数量（默认 {COUNT}）")
    args = parser.parse_args()
    if args.count <= 0:
        print("[启动失败] --count 必须大于 0。")
        return 2

    out_dir = Path(args.out_dir).expanduser()
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir = out_dir.resolve()
    count = args.count

    bad_dir_resolved = (SRC_DIR / "bad").resolve()
    pngs = [p for p in sorted(SRC_DIR.rglob("*.png")) if bad_dir_resolved not in p.resolve().parents]
    print(f"[挑选] 扫描到 {len(pngs)} 张 png", flush=True)
    if not pngs:
        print("[启动失败] raw 目录下没有找到 png。")
        return 2

    paths: list[Path] = []
    feats: list[np.ndarray] = []
    for i, p in enumerate(pngs, 1):
        f = extract_feature(p)
        if f is None:
            print(f"[跳过] 无法读取图片：{p}")
            continue
        paths.append(p)
        feats.append(f)
        if i % 200 == 0:
            print(f"[挑选] 已提取特征 {i}/{len(pngs)}", flush=True)
    if not feats:
        print("[启动失败] 没有可用的图片。")
        return 2

    matrix = np.stack(feats)
    selected = pick_diverse(matrix, count)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[挑选] 共选出 {len(selected)} 张（按差异/选中顺序），复制到 {out_dir}", flush=True)
    copied = skipped = 0
    for rank, idx in enumerate(selected, 1):
        src_path = paths[idx]
        dest = out_dir / src_path.name
        if dest.exists():
            if dest.stat().st_size == src_path.stat().st_size and dest.read_bytes() == src_path.read_bytes():
                print(f"  #{rank:02d}  {src_path.relative_to(PROJECT_ROOT)}  （已存在相同文件，跳过）", flush=True)
                skipped += 1
                continue
            dest = out_dir / f"{src_path.stem}_{rank}{src_path.suffix}"
            while dest.exists():
                dest = out_dir / f"{src_path.stem}_{rank}_{copied}{src_path.suffix}"
        shutil.copy2(src_path, dest)
        copied += 1
        print(f"  #{rank:02d}  {src_path.relative_to(PROJECT_ROOT)}", flush=True)

    print(f"[挑选] 完成：新复制 {copied} 张，已存在跳过 {skipped} 张，输出目录：{out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
