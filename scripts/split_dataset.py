# -*- coding: utf-8 -*-
"""
split_dataset.py —— 按 session 划分训练集/验证集（85% / 15%），并复制为 YOLO 数据集。

功能：
  1. 统计指定目录（默认 datasets\\tmp_raw，也可直接指定 raw\\v3 等）下各 session_* 文件夹的 PNG
     数量、正样本（有 txt 标注且至少一个目标框）与负样本（无对应 txt 或 txt 为空）数量；
  2. 用固定随机种子打乱 session 顺序（可复现），以 session 为最小单位整体分配，
     保证同一 session 的图片不会跨 train/val；
  3. 优先处理正样本数量较多的 session，避免 val 被单个大 session 主导；
  4. 多轮随机贪心 + 局部搜索（单 session 移动 / 跨集合交换），使正样本数量接近 85:15，
     同时兼顾 Bounding Box 总数及小/中/大尺寸分布；
  5. 在每个集合内从各自 session 的负样本中随机抽取约 5%（`--neg-ratio`）混入，
     多余的负样本不复制，保证 train / val 的负样本比例都接近目标；
  6. 打印 train/val 目标分布并与目标比例对比，人工确认后复制 PNG 并写入 YOLO 标签到指定目录
     （默认 datasets\\tmp）。

标注为 YOLO txt 格式（与 PNG 同名，每行 `class cx cy w h`，归一化坐标）；
缺失 txt 或 txt 内容为空的图片按负样本（空标签）处理。仅保留 `--label` 指定的类别（默认
monster），其余类别忽略。BBox 尺寸按 COCO 习惯用 sqrt(面积)：< 32px 小，32~96px 中，
>= 96px 大（可用 --small/--medium 调整），像素尺寸由归一化宽高乘以图片宽高得到。

用法（项目根目录下）：
    python scripts/split_dataset.py
    python scripts/split_dataset.py --src raw/v3 --out datasets/v3
    python scripts/split_dataset.py --seed 42 --rounds 300 --neg-ratio 0.05 --yes
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import struct
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 参与 session 分配的指标：正样本图片数、bbox 总数、小/中/大 bbox、负样本数（仅统计不参与 85:15）
METRIC_NAMES = ["positives", "bboxes", "small", "medium", "large", "negatives"]
SPLIT_METRICS = METRIC_NAMES[:5]  # 参与 85/15 目标优化的指标
# 优化时各指标的权重（正样本图片数为主，其余辅助对齐分布）
METRIC_WEIGHTS = {
    "positives": 1.0,
    "bboxes": 0.25,
    "small": 0.08,
    "medium": 0.08,
    "large": 0.08,
}


@dataclass
class SessionStats:
    name: str
    path: Path
    pngs: list[Path] = field(default_factory=list)
    positives: list[Path] = field(default_factory=list)
    negatives: list[Path] = field(default_factory=list)
    metrics: list[float] = field(default_factory=lambda: [0.0] * len(METRIC_NAMES))

    @property
    def n_images(self) -> int:
        return len(self.positives)


def png_size(path: Path) -> tuple[int, int] | None:
    """从 PNG 文件头读取 (width, height)，避免为读尺寸而解码整张图。"""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
        if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n":
            return None
        return struct.unpack(">II", head[16:24])
    except OSError:
        return None


def bbox_size_class(w: float, h: float, small: float, medium: float) -> int:
    """返回尺寸类别索引：0=小 1=中 2=大（按 sqrt(面积) 像素）。"""
    side = math.sqrt(max(w, 0.0) * max(h, 0.0))
    if side < small:
        return 0
    if side < medium:
        return 1
    return 2


def read_classes(src: Path) -> list[str]:
    """读取 classes.txt（src 或 src 上级目录）；不存在时默认 ['monster']。"""
    for cand in (src / "classes.txt", src.parent / "classes.txt"):
        if cand.is_file():
            names = [ln.strip() for ln in cand.read_text(encoding="utf-8-sig").splitlines() if ln.strip()]
            if names:
                return names
    return ["monster"]


def parse_yolo_txt(txt_path: Path, target_ids: set[int]) -> list[tuple[float, float, float, float]]:
    """读取 YOLO txt 中属于目标类别的框 (cx, cy, w, h)（归一化，已校验有效性）。"""
    try:
        text = txt_path.read_text(encoding="utf-8-sig")
    except OSError:
        return []
    boxes: list[tuple[float, float, float, float]] = []
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = int(float(parts[0]))
            cx, cy, w, h = (float(v) for v in parts[1:5])
        except ValueError:
            continue
        if cls_id not in target_ids:
            continue
        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(w) and math.isfinite(h)):
            continue
        if w <= 0 or h <= 0:
            continue
        boxes.append((cx, cy, w, h))
    return boxes


def scan_image(png: Path, target_ids: set[int], small: float, medium: float):
    """返回 (是否正样本, boxes, (小,中,大)计数)。无 txt 或 txt 无有效目标框视为负样本。"""
    txt = png.with_suffix(".txt")
    if not txt.is_file():
        return False, [], (0, 0, 0)
    boxes = parse_yolo_txt(txt, target_ids)
    if not boxes:
        return False, [], (0, 0, 0)

    size = png_size(png)
    cls_counts = [0, 0, 0]
    if size is not None:
        img_w, img_h = size
        for _cx, _cy, w, h in boxes:
            c = bbox_size_class(w * img_w, h * img_h, small, medium)
            cls_counts[c] += 1
    return True, boxes, tuple(cls_counts)


def find_session_dirs(src: Path) -> list[Path]:
    """查找 session_* 目录：先在 src 下找，没有则在其一级子目录（如 raw/v3）中找。"""
    def _sessions_in(root: Path) -> list[Path]:
        return sorted(
            (p for p in root.iterdir() if p.is_dir() and p.name.startswith("session_")),
            key=lambda p: (int(p.name.split("_")[1]) if p.name.split("_")[1].isdigit() else 10**9, p.name),
        )

    if not src.is_dir():
        raise SystemExit(f"[错误] 目录不存在: {src}")
    dirs = _sessions_in(src)
    if not dirs:
        candidates = [d for d in sorted(src.iterdir()) if d.is_dir() and _sessions_in(d)]
        if len(candidates) == 1:
            dirs = _sessions_in(candidates[0])
            print(f"[信息] {src} 下未直接找到 session_*，使用子目录 {candidates[0]}")
        elif len(candidates) > 1:
            names = ", ".join(c.name for c in candidates)
            raise SystemExit(f"[错误] {src} 下有多个包含 session_* 的目录（{names}），请用 --src 指定其一。")
    if not dirs:
        raise SystemExit(f"[错误] {src} 下未找到 session_* 目录。")
    return dirs


def collect_stats(src: Path, target_ids: set[int], small: float, medium: float) -> list[SessionStats]:
    sessions: list[SessionStats] = []
    for d in find_session_dirs(src):
        pngs = sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() == ".png")
        st = SessionStats(name=d.name, path=d, pngs=pngs)

        n_boxes = 0
        n_small = n_medium = n_large = 0
        for png in pngs:
            is_pos, boxes, (c0, c1, c2) = scan_image(png, target_ids, small, medium)
            if is_pos:
                st.positives.append(png)
                n_boxes += len(boxes)
                n_small += c0
                n_medium += c1
                n_large += c2
            else:
                st.negatives.append(png)

        st.metrics = [float(len(st.positives)), float(n_boxes),
                      float(n_small), float(n_medium), float(n_large), float(len(st.negatives))]
        sessions.append(st)
    return sessions


def aggregate(sessions: list[SessionStats]) -> list[float]:
    tot = [0.0] * len(METRIC_NAMES)
    for s in sessions:
        for i, v in enumerate(s.metrics):
            tot[i] += v
    return tot


def optimize(sessions: list[SessionStats], seed: int, target_ratio: float, rounds: int,
             tol_abs: float = 1e-3) -> tuple[list[SessionStats], set[int], float]:
    """多轮随机贪心 + 局部搜索，返回最优 (按分配顺序的 sessions, val 索引集合, loss)。"""
    total = aggregate(sessions)
    n_total_pos = total[0]
    if n_total_pos <= 0:
        raise SystemExit("[错误] 没有任何正样本（带有效标注的图片），无法划分。")

    def loss_fn(v: list[float], val_max_session: float) -> float:
        err = 0.0
        for i, name in enumerate(SPLIT_METRICS):
            if total[i] <= 0:
                continue
            ratio = v[i] / total[i]
            err += METRIC_WEIGHTS[name] * ((ratio - target_ratio) / target_ratio) ** 2
        # 惩罚 val 被单个 session 主导：单个 session 不应超过 val 目标量的 50%
        val_target = target_ratio * n_total_pos
        if val_target > 0 and val_max_session > 0.5 * val_target:
            err += 0.5 * ((val_max_session / (0.5 * val_target)) - 1.0) ** 2
        # train / val 均不能为空
        if v[0] <= 0 or v[0] >= n_total_pos:
            err += 1000.0
        return err

    n = len(sessions)

    def greedy_assign(order: list[SessionStats]) -> set[int]:
        v = [0.0] * len(METRIC_NAMES)
        vmax = 0.0
        chosen = [False] * len(order)
        for k, s in enumerate(order):
            nv = [v[i] + s.metrics[i] for i in range(len(METRIC_NAMES))]
            nvmax = max(vmax, s.metrics[0])
            if loss_fn(nv, nvmax) < loss_fn(v, vmax):
                v, vmax, chosen[k] = nv, nvmax, True
        return {i for i, c in enumerate(chosen) if c}

    def eval_split(order: list[SessionStats], val_set: set[int]) -> tuple[float, list[float], float]:
        v = [0.0] * len(METRIC_NAMES)
        vmax = 0.0
        for i in val_set:
            m = order[i].metrics
            for j in range(len(METRIC_NAMES)):
                v[j] += m[j]
            vmax = max(vmax, m[0])
        return loss_fn(v, vmax), v, vmax

    def local_search(order: list[SessionStats], val_set: set[int]) -> set[int]:
        in_val = [i in val_set for i in range(n)]
        v, vmax = [0.0] * len(METRIC_NAMES), 0.0
        for i in range(n):
            if in_val[i]:
                for j in range(len(METRIC_NAMES)):
                    v[j] += order[i].metrics[j]
                vmax = max(vmax, order[i].metrics[0])
        cur = loss_fn(v, vmax)
        iters = 0
        while iters < 30000:
            best_gain = 1e-12
            best_move = None
            # 单点移动：val -> train 或 train -> val
            for i in range(n):
                s = -1.0 if in_val[i] else 1.0
                m = order[i].metrics
                nv = [v[j] + s * m[j] for j in range(len(METRIC_NAMES))]
                nmax = vmax
                if s > 0 and m[0] > nmax:
                    nmax = m[0]
                elif s < 0 and m[0] >= vmax - 1e-12:
                    nmax = max((order[k].metrics[0] for k in range(n) if in_val[k] and k != i), default=0.0)
                l = loss_fn(nv, nmax)
                if cur - l > best_gain:
                    best_gain = cur - l
                    best_move = ("flip", i, l, nv, nmax)
            # 交换 1 个 val 与 1 个 train
            val_list = [i for i in range(n) if in_val[i]]
            train_list = [i for i in range(n) if not in_val[i]]
            for a in val_list:
                ma = order[a].metrics
                for b in train_list:
                    mb = order[b].metrics
                    nv = [v[j] - ma[j] + mb[j] for j in range(len(METRIC_NAMES))]
                    nmax = max((order[k].metrics[0] for k in range(n)
                                if (in_val[k] and k != a) or k == b), default=0.0)
                    l = loss_fn(nv, nmax)
                    if cur - l > best_gain:
                        best_gain = cur - l
                        best_move = ("swap", a, b, l, nv, nmax)
            iters += 1
            if best_move is None:
                break
            if best_move[0] == "flip":
                _, i, l, nv, nmax = best_move
                in_val[i] = not in_val[i]
            else:
                _, a, b, l, nv, nmax = best_move
                in_val[a] = False
                in_val[b] = True
            cur, v, vmax = l, nv, nmax
        return {i for i in range(n) if in_val[i]}

    rng = random.Random(seed)
    candidates: list[tuple[float, list[SessionStats], set[int]]] = []
    for r in range(max(1, rounds)):
        # 固定种子生成可复现的随机顺序
        order = list(sessions)
        rng.shuffle(order)
        if r % 3 != 2:
            # 多数轮次优先处理大 session（shuffle 后稳定按正样本数降序，同数量顺序随机）
            order.sort(key=lambda s: -s.n_images)
        val_set = greedy_assign(order)
        l, _v, _m = eval_split(order, val_set)
        candidates.append((l, order, val_set))

    candidates.sort(key=lambda x: x[0])
    best: tuple[float, list[SessionStats], set[int]] | None = None
    for l, order, val_set in candidates[: min(len(candidates), 12)]:
        val_set2 = local_search(order, val_set)
        l2, _, _ = eval_split(order, val_set2)
        if best is None or l2 < best[0]:
            best = (l2, order, val_set2)
        if l2 <= tol_abs:
            break

    assert best is not None
    return best[1], best[2], best[0]


def sample_negatives(sessions: list[SessionStats], idx_set: set[int], split: str,
                     seed: int, neg_ratio: float) -> tuple[list[Path], int]:
    """从该集合所属 session 的负样本中随机抽取，使负样本占集合总图片的 neg_ratio。

    返回 (选中的负样本路径列表, 目标数量)。
    """
    pos_count = sum(sessions[i].n_images for i in idx_set)
    if pos_count <= 0 or neg_ratio <= 0:
        return [], 0
    target = int(round(pos_count * neg_ratio / (1.0 - neg_ratio)))
    pool = [p for i in sorted(idx_set) for p in sessions[i].negatives]
    rng = random.Random(f"{seed}-{split}-negatives")
    if target >= len(pool):
        return list(pool), target
    picked = set(rng.sample(pool, target))
    # 保持稳定顺序（session、文件名）
    return [p for p in pool if p in picked], target


def fmt_row(name: str, m: list[float], total: list[float]) -> str:
    def ratio(i):
        return f"{(m[i] / total[i] * 100) if total[i] > 0 else 0:5.1f}%"
    parts = [f"{name:<6}", f"{ratio(0):>7}", f"{ratio(1):>7}", f"{ratio(2):>7}",
             f"{ratio(3):>7}", f"{ratio(4):>7}", f"{ratio(5):>7}"]
    return " ".join(parts)


def write_yolo_label(txt_path: Path, png: Path, target_ids: set[int], target_id_out: int = 0) -> bool:
    """把源 YOLO txt 中目标类别重映射为 target_id_out 写出；无有效框返回 False（空标签）。"""
    src_txt = png.with_suffix(".txt")
    boxes = parse_yolo_txt(src_txt, target_ids) if src_txt.is_file() else []
    lines = [f"{target_id_out} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cx, cy, w, h in boxes]
    txt_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return bool(lines)


def copy_dataset(
    out: Path,
    sessions: list[SessionStats],
    train_set: set[int],
    val_set: set[int],
    train_negs: list[Path],
    val_negs: list[Path],
    target_ids: set[int],
) -> dict:
    """复制正样本 PNG + 选中的负样本，并写入 YOLO 标签。返回复制统计。"""
    selected: list[tuple[str, Path]] = []
    for split_name, idx_set, negs in (("train", train_set, train_negs), ("val", val_set, val_negs)):
        for i in sorted(idx_set):
            for p in sessions[i].positives:
                selected.append((split_name, p))
        for p in negs:
            selected.append((split_name, p))

    # 检查跨 session / 集合重名文件，重名时加 session 前缀
    name_counts: dict[str, int] = {}
    for _split, p in selected:
        name_counts[p.name] = name_counts.get(p.name, 0) + 1

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    stats = {"train": {"positives": 0, "negatives": 0},
             "val": {"positives": 0, "negatives": 0},
             "renamed": 0}
    neg_set = set(train_negs) | set(val_negs)

    for split_name, png in selected:
        fname = png.name
        if name_counts.get(fname, 1) > 1:
            fname = f"{png.parent.name}__{fname}"
            stats["renamed"] += 1
        shutil.copy2(png, out / "images" / split_name / fname)

        txt_path = out / "labels" / split_name / (Path(fname).stem + ".txt")
        if png in neg_set:
            txt_path.write_text("", encoding="utf-8")
            stats[split_name]["negatives"] += 1
        else:
            write_yolo_label(txt_path, png, target_ids, 0)
            stats[split_name]["positives"] += 1
    return stats


def write_yaml(out: Path, classes: list[str]) -> None:
    yaml_lines = [
        f"path: {out.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "",
        "names:",
    ]
    for i, c in enumerate(classes):
        yaml_lines.append(f"  {i}: {c}")
    (out / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    (out / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="按 session 划分 train/val 并导出 YOLO 数据集")
    p.add_argument("--src", type=Path, default=PROJECT_ROOT / "datasets" / "tmp_raw",
                   help="session 所在目录（默认 datasets/tmp_raw；可直接指向 raw/v3）")
    p.add_argument("--out", type=Path, default=PROJECT_ROOT / "datasets" / "tmp",
                   help="输出数据集目录（默认 datasets/tmp）")
    p.add_argument("--train-ratio", type=float, default=0.85, help="训练集比例（默认 0.85）")
    p.add_argument("--neg-ratio", type=float, default=0.05,
                   help="每个集合中负样本占总图片的比例（默认 0.05）")
    p.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    p.add_argument("--rounds", type=int, default=200, help="随机贪心轮数（默认 200）")
    p.add_argument("--label", default="monster", help="参与统计与导出的标注类别（默认 monster）")
    p.add_argument("--small", type=float, default=32.0, help="小目标阈值：sqrt(面积) < 该像素值（默认 32）")
    p.add_argument("--medium", type=float, default=96.0, help="中目标阈值：sqrt(面积) < 该像素值（默认 96）")
    p.add_argument("--yes", "-y", action="store_true", help="跳过确认直接复制")
    p.add_argument("--no-copy", action="store_true", help="只划分并打印统计，不复制")
    args = p.parse_args()

    target_ratio = round(1.0 - args.train_ratio, 6)
    if not (0.0 <= args.neg_ratio < 1.0):
        raise SystemExit("[错误] --neg-ratio 需在 [0, 1) 范围内。")

    print(f"[读取] {args.src}")
    classes_src = read_classes(args.src)
    lower = [c.lower() for c in classes_src]
    label_l = args.label.lower()
    if label_l in lower:
        target_ids = {lower.index(label_l)}
    else:
        print(f"[提示] classes.txt 中没有类别 {args.label!r}（现有 {classes_src}），按 class id 0 处理。")
        target_ids = {0}

    sessions = collect_stats(args.src, target_ids, args.small, args.medium)
    if not sessions:
        raise SystemExit("[错误] 没有找到任何 session。")

    total_png = sum(len(s.pngs) for s in sessions)
    total_pos = sum(len(s.positives) for s in sessions)
    total_neg = sum(len(s.negatives) for s in sessions)
    print(f"\n[统计] 共 {len(sessions)} 个 session，{total_png} 张 .png"
          f"（正样本 {total_pos}，负样本 {total_neg}）")
    print(f"{'session':<14}{'png':>6}{'正样本':>8}{'负样本':>8}{'bbox':>7}{'小/中/大':>14}")
    for s in sessions:
        m = s.metrics
        print(f"{s.name:<14}{len(s.pngs):>6}{int(m[0]):>8}{int(m[5]):>8}{int(m[1]):>7}"
              f"{int(m[2]):>7}/{int(m[3])}/{int(m[4])}")

    order, val_set, best_loss = optimize(sessions, args.seed, target_ratio, args.rounds)
    train_set = set(range(len(order))) - val_set
    train_negs, train_neg_target = sample_negatives(order, train_set, "train", args.seed, args.neg_ratio)
    val_negs, val_neg_target = sample_negatives(order, val_set, "val", args.seed, args.neg_ratio)

    train_m = aggregate([order[i] for i in sorted(train_set)])
    val_m = aggregate([order[i] for i in sorted(val_set)])
    total = [train_m[i] + val_m[i] for i in range(len(METRIC_NAMES))]

    print(f"\n[划分结果] seed={args.seed} rounds={args.rounds} loss={best_loss:.6f}")
    print(f"{'':<6} {'pos':>7} {'bboxes':>7} {'small':>7} {'medium':>7} {'large':>7} {'neg':>7}")
    print(fmt_row("目标", [total[i] * target_ratio for i in range(len(SPLIT_METRICS))] + [0.0], total))
    print(fmt_row("Train", train_m, total))
    print(fmt_row("Val", val_m, total))
    print("  （上表 pos/bbox/尺寸为占全体比例；neg 为源数据负样本占全体比例，实际混入量见下方）")

    train_pos = int(train_m[0])
    val_pos = int(val_m[0])
    train_total = train_pos + len(train_negs)
    val_total = val_pos + len(val_negs)

    def neg_line(name: str, pos: int, n_neg: int, target_n: int) -> str:
        tot = pos + n_neg
        ratio = n_neg / tot * 100 if tot else 0.0
        return (f"  {name}: 正样本 {pos} + 负样本 {n_neg}/{tot} = {ratio:.2f}%"
                f"（目标 {args.neg_ratio * 100:.1f}% ≈ {target_n} 张）")

    print("\n[负样本混入]")
    print(neg_line("Train", train_pos, len(train_negs), train_neg_target))
    print(neg_line("Val  ", val_pos, len(val_negs), val_neg_target))
    if len(train_negs) < train_neg_target:
        print("  [提示] Train 所属 session 的负样本不足，已全部使用。")
    if len(val_negs) < val_neg_target:
        print("  [提示] Val 所属 session 的负样本不足，已全部使用。")

    print("\n[明细]")
    print(f"  Train: {len(train_set)} sessions, 共 {train_total} 张 (正 {train_pos} + 负 {len(train_negs)}), "
          f"{train_pos} 张有怪物标注, {int(train_m[1])} 个 bbox "
          f"(小 {int(train_m[2])} / 中 {int(train_m[3])} / 大 {int(train_m[4])})")
    print(f"  Val:   {len(val_set)} sessions, 共 {val_total} 张 (正 {val_pos} + 负 {len(val_negs)}), "
          f"{val_pos} 张有怪物标注, {int(val_m[1])} 个 bbox "
          f"(小 {int(val_m[2])} / 中 {int(val_m[3])} / 大 {int(val_m[4])})")
    val_sizes = [order[i].n_images for i in sorted(val_set)]
    if val_sizes:
        print(f"  Val session 正样本数: min={min(val_sizes)}, max={max(val_sizes)}, "
              f"最大占比={max(val_sizes) / max(1, val_pos) * 100:.1f}%")
    print(f"  Val sessions: {', '.join(order[i].name for i in sorted(val_set, key=lambda i: order[i].name))}")

    if args.no_copy:
        return

    # 确认后复制
    out: Path = args.out
    if not args.yes:
        try:
            ans = input(f"\n确认复制到 {out} ? [y/N] ").strip().lower()
        except EOFError:
            ans = ""
        if ans not in ("y", "yes"):
            print("已取消，未复制任何文件。")
            return

    if out.exists() and any((out / sub).exists() and any((out / sub).iterdir())
                            for sub in ("images/train", "images/val")):
        raise SystemExit(f"[错误] {out} 下已存在非空的 images/train 或 images/val，请先清空或指定 --out。")

    classes = [label_l]
    stats = copy_dataset(out, order, train_set, val_set, train_negs, val_negs, target_ids)
    write_yaml(out, classes)

    manifest = {
        "src": str(args.src.resolve()),
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "val_ratio": target_ratio,
        "neg_ratio": args.neg_ratio,
        "loss": best_loss,
        "label": label_l,
        "sessions": {
            "train": sorted(order[i].name for i in train_set),
            "val": sorted(order[i].name for i in val_set),
        },
        "negatives": {
            "train": [f"{p.parent.name}/{p.name}" for p in train_negs],
            "val": [f"{p.parent.name}/{p.name}" for p in val_negs],
        },
        "stats": {
            "train": {"positives": train_pos, "negatives": len(train_negs), "total": train_total,
                      **dict(zip(METRIC_NAMES[1:5], [int(x) for x in train_m[1:5]]))},
            "val": {"positives": val_pos, "negatives": len(val_negs), "total": val_total,
                    **dict(zip(METRIC_NAMES[1:5], [int(x) for x in val_m[1:5]]))},
            "total": dict(zip(METRIC_NAMES, [int(x) for x in total])),
        },
    }
    (out / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"\n[完成] 已复制到 {out}")
    tr, va = stats["train"], stats["val"]
    print(f"  train: {tr['positives'] + tr['negatives']} 张 (正 {tr['positives']} + 负 {tr['negatives']}), "
          f"val: {va['positives'] + va['negatives']} 张 (正 {va['positives']} + 负 {va['negatives']})"
          f"{', 重命名: ' + str(stats['renamed']) if stats['renamed'] else ''}")
    print(f"  {out / 'data.yaml'}")


if __name__ == "__main__":
    main()
