# -*- coding: utf-8 -*-
"""synth_dataset.py —— 基于透明怪物 PNG 的零人工标注 YOLO 单类数据集生成器。

功能：
  1. 读取 monsters/ 目录下的透明 PNG（支持递归子目录、中文路径）。
  2. 读取 bg/ 目录下的游戏地图背景图（若目录为空，可自动回退为随机合成背景以便快速测试）。
  3. 可选读取 distractors/ 目录下的负样本透明 PNG（如掉落物、NPC、玩家时装），贴入背景但不打标签。
  4. 自动按主体透明度（默认 alpha >= 160）提取核心实体框，避免头顶光环等半透明特效把框撑大。
  5. 对每只怪物随机施加增强：
       - 水平翻转（左右朝向）
       - 缩放、轻微拉伸/压扁、仿射错切（模拟走路起伏/受击后仰）
       - 亮度/对比度抖动、受击闪白
       - 半透明淡出（alpha 0.35 ~ 1.0）
       - 伤害数字遮挡与简单技能光效遮挡
  6. 自动混入约 neg_prob（默认 5%）的负样本：纯背景 + 道具（distractors），0 只怪，对应空的 .txt 标签。
  7. 输出标准 YOLO 单类数据集（images/train, images/val, labels/train, labels/val, data.yaml）
     以及可选的带框预览图（preview/）。

依赖：
  pip install opencv-python numpy

用法示例：
  python synth_dataset.py --monsters monsters --bg bg --out yolo_dataset --num 2000 --val-ratio 0.15
  python synth_dataset.py --monsters monsters --bg bg --distractors distractors --out yolo_dataset --num 5000
  python synth_dataset.py --monsters monsters --out yolo_dataset --num 200 --allow-fake-bg
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import random
import shutil
import sys
from typing import Iterable

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass
class SpriteAsset:
    path: Path
    bgr: np.ndarray        # [H, W, 3] uint8
    alpha: np.ndarray      # [H, W] float32 in [0, 1]
    core_mask: np.ndarray  # [H, W] uint8 in {0, 255}，主体实体掩码（不含弱光环）


def imread_unicode(path: Path, flags: int = cv2.IMREAD_UNCHANGED) -> np.ndarray | None:
    """兼容 Windows 中文路径读取图片。"""
    try:
        raw = np.fromfile(str(path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, flags)
    except Exception:
        return None


def imwrite_unicode(path: Path, img: np.ndarray, params: list[int] | None = None) -> bool:
    """兼容 Windows 中文路径保存图片。"""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        ext = path.suffix.lower() or ".png"
        ok, buf = cv2.imencode(ext, img, params or [])
        if not ok:
            return False
        buf.tofile(str(path))
        return True
    except Exception:
        return False


def list_images(directory: Path | None, only_png: bool = False) -> list[Path]:
    if directory is None or not directory.exists():
        return []
    exts = {".png"} if only_png else IMAGE_EXTS
    return sorted(
        p for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in exts
    )


def extract_core_mask(alpha_u8: np.ndarray, core_alpha: int, min_core_pixels: int = 30) -> np.ndarray:
    """提取主体掩码，过滤头顶光环等弱半透明像素；若本身为半透明怪则自动降阈值回退。"""
    mask = (alpha_u8 >= core_alpha).astype(np.uint8) * 255
    if int(cv2.countNonZero(mask)) < min_core_pixels:
        for fallback in (96, 48, 24, 8):
            cand = (alpha_u8 >= fallback).astype(np.uint8) * 255
            if int(cv2.countNonZero(cand)) >= min_core_pixels:
                mask = cand
                break
        else:
            mask = (alpha_u8 > 0).astype(np.uint8) * 255
    return mask


def load_sprite(path: Path, core_alpha: int) -> SpriteAsset | None:
    img = imread_unicode(path, cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3:
        return None

    if img.shape[2] == 4:
        bgr = img[:, :, :3].copy()
        alpha_u8 = img[:, :, 3].copy()
    elif img.shape[2] == 3:
        bgr = img.copy()
        alpha_u8 = np.full(bgr.shape[:2], 255, dtype=np.uint8)
    else:
        return None

    nz = cv2.findNonZero((alpha_u8 > 4).astype(np.uint8))
    if nz is None:
        return None
    x, y, w, h = cv2.boundingRect(nz)
    if w < 8 or h < 8:
        return None

    bgr = bgr[y:y + h, x:x + w]
    alpha_u8 = alpha_u8[y:y + h, x:x + w]
    core_mask = extract_core_mask(alpha_u8, core_alpha=core_alpha)

    # 把完全透明像素的 RGB 填成前景均值色，避免缩放/仿射插值时边缘渗黑
    fg = alpha_u8 > 32
    if np.any(fg):
        mean_bgr = bgr[fg].mean(axis=0).astype(np.uint8)
        bgr = bgr.copy()
        bgr[alpha_u8 == 0] = mean_bgr

    return SpriteAsset(
        path=path,
        bgr=bgr,
        alpha=alpha_u8.astype(np.float32) / 255.0,
        core_mask=core_mask,
    )


def make_fake_background(width: int, height: int, rng: random.Random) -> np.ndarray:
    """无背景图时生成的简单渐变+噪声背景，仅用于管线冒烟测试。"""
    c1 = np.array([rng.randint(25, 190) for _ in range(3)], dtype=np.float32)
    c2 = np.array([rng.randint(25, 190) for _ in range(3)], dtype=np.float32)
    t = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    bg = (c1 * (1.0 - t) + c2 * t)
    bg = np.broadcast_to(bg, (height, width, 3)).copy()

    # 画一点横向“地面”与几何块，模拟游戏场景纹理
    ground_y = rng.randint(int(height * 0.55), int(height * 0.90))
    ground_color = [rng.randint(35, 150) for _ in range(3)]
    cv2.rectangle(bg, (0, ground_y), (width, height), ground_color, -1)
    for _ in range(rng.randint(3, 10)):
        px = rng.randint(0, width - 80)
        py = rng.randint(int(height * 0.25), height - 30)
        pw = rng.randint(40, 180)
        ph = rng.randint(10, 45)
        col = [rng.randint(30, 180) for _ in range(3)]
        cv2.rectangle(bg, (px, py), (px + pw, py + ph), col, -1)

    noise = np.random.normal(0, 4.0, bg.shape).astype(np.float32)
    return np.clip(bg + noise, 0, 255).astype(np.uint8)


def sample_background(
    bg_paths: list[Path],
    out_w: int,
    out_h: int,
    rng: random.Random,
    allow_fake_bg: bool,
) -> np.ndarray:
    if not bg_paths:
        if not allow_fake_bg:
            raise RuntimeError("bg/ 目录没有找到背景图。请放入真实地图截图，或加上 --allow-fake-bg 做测试。")
        return make_fake_background(out_w, out_h, rng)

    bg_path = rng.choice(bg_paths)
    bg = imread_unicode(bg_path, cv2.IMREAD_COLOR)
    if bg is None or bg.ndim != 3:
        if allow_fake_bg:
            return make_fake_background(out_w, out_h, rng)
        raise RuntimeError(f"无法读取背景图: {bg_path}")

    bh, bw = bg.shape[:2]
    # 随机裁剪或缩放适配目标画布尺寸
    if bw >= out_w and bh >= out_h and rng.random() < 0.75:
        x0 = rng.randint(0, bw - out_w)
        y0 = rng.randint(0, bh - out_h)
        canvas = bg[y0:y0 + out_h, x0:x0 + out_w].copy()
    else:
        scale = max(out_w / max(1, bw), out_h / max(1, bh)) * rng.uniform(1.0, 1.25)
        nw = max(out_w, int(round(bw * scale)))
        nh = max(out_h, int(round(bh * scale)))
        resized = cv2.resize(bg, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x0 = rng.randint(0, nw - out_w)
        y0 = rng.randint(0, nh - out_h)
        canvas = resized[y0:y0 + out_h, x0:x0 + out_w].copy()

    # 轻度背景颜色/亮度扰动，提升泛化
    if rng.random() < 0.6:
        alpha = rng.uniform(0.85, 1.15)
        beta = rng.uniform(-12, 12)
        canvas = np.clip(canvas.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        canvas = cv2.flip(canvas, 1)
    return canvas


def transform_sprite(
    sprite: SpriteAsset,
    rng: random.Random,
    flip_prob: float,
    scale_range: tuple[float, float],
    stretch_range: tuple[float, float],
    shear_max: float,
    flash_prob: float,
    fade_prob: float,
    min_fade_alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回变换后的 (bgr, alpha_float, core_mask_u8)。"""
    bgr = sprite.bgr.copy()
    alpha = sprite.alpha.copy()
    core = sprite.core_mask.copy()

    # 1. 水平翻转（模拟左/右朝向）
    if rng.random() < flip_prob:
        bgr = cv2.flip(bgr, 1)
        alpha = cv2.flip(alpha, 1)
        core = cv2.flip(core, 1)

    # 2. 缩放 + 轻微拉伸/压扁（模拟走路弹跳、动作幅度）
    base_scale = rng.uniform(scale_range[0], scale_range[1])
    aspect_jitter = rng.uniform(stretch_range[0], stretch_range[1])
    sx = base_scale * aspect_jitter
    sy = base_scale / max(0.5, aspect_jitter)

    h, w = bgr.shape[:2]
    nw = max(8, int(round(w * sx)))
    nh = max(8, int(round(h * sy)))
    interp = cv2.INTER_NEAREST if (base_scale >= 1.0 and rng.random() < 0.5) else cv2.INTER_LINEAR
    bgr = cv2.resize(bgr, (nw, nh), interpolation=interp)
    alpha = cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_LINEAR)
    core = cv2.resize(core, (nw, nh), interpolation=cv2.INTER_NEAREST)

    # 3. 轻微仿射错切/旋转（模拟受击后仰、移动倾斜）
    if shear_max > 0 and rng.random() < 0.65:
        shx = rng.uniform(-shear_max, shear_max)
        angle = rng.uniform(-6.0, 6.0)
        pad = int(max(nw, nh) * 0.25) + 4
        ch, cw = nh + 2 * pad, nw + 2 * pad
        cx, cy = cw * 0.5, ch * 0.5
        M_rot = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
        M_rot[0, 1] += shx
        M_shift = np.array([[1.0, 0.0, pad], [0.0, 1.0, pad], [0.0, 0.0, 1.0]], dtype=np.float32)
        M_rot3 = np.vstack([M_rot, [0.0, 0.0, 1.0]]).astype(np.float32)
        M = (M_rot3 @ M_shift)[:2, :]

        border_val = tuple(int(v) for v in bgr.reshape(-1, 3).mean(axis=0))
        bgr = cv2.warpAffine(bgr, M, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=border_val)
        alpha = cv2.warpAffine(alpha, M, (cw, ch), flags=cv2.INTER_LINEAR, borderValue=0.0)
        core = cv2.warpAffine(core, M, (cw, ch), flags=cv2.INTER_NEAREST, borderValue=0)

        # 重新裁紧到非透明区域
        nz = cv2.findNonZero((alpha > 0.02).astype(np.uint8))
        if nz is not None:
            x, y, bw, bh = cv2.boundingRect(nz)
            bgr = bgr[y:y + bh, x:x + bw]
            alpha = alpha[y:y + bh, x:x + bw]
            core = core[y:y + bh, x:x + bw]

    # 4. 亮度/对比度轻微抖动
    if rng.random() < 0.7:
        gain = rng.uniform(0.82, 1.18)
        bias = rng.uniform(-16, 16)
        bgr = np.clip(bgr.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)

    # 5. 受击闪白
    if rng.random() < flash_prob:
        flash_strength = rng.uniform(0.35, 0.85)
        white = np.full_like(bgr, 255, dtype=np.float32)
        bgr = np.clip(bgr.astype(np.float32) * (1.0 - flash_strength) + white * flash_strength, 0, 255).astype(np.uint8)

    # 6. 半透明淡出（模拟死亡淡出或透明状态）
    if rng.random() < fade_prob:
        opacity = rng.uniform(min_fade_alpha, 0.92)
        alpha = alpha * opacity

    return bgr, np.clip(alpha, 0.0, 1.0), core


def compute_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return inter / float(area_a + area_b - inter)


def alpha_blend(canvas: np.ndarray, bgr: np.ndarray, alpha: np.ndarray, x: int, y: int) -> None:
    """将 sprite 透明融合到 canvas 指定左上角 (x, y)（自动裁剪越界）。"""
    ch, cw = canvas.shape[:2]
    sh, sw = bgr.shape[:2]

    dx1 = max(0, x)
    dy1 = max(0, y)
    dx2 = min(cw, x + sw)
    dy2 = min(ch, y + sh)
    if dx2 <= dx1 or dy2 <= dy1:
        return

    sx1 = dx1 - x
    sy1 = dy1 - y
    sx2 = sx1 + (dx2 - dx1)
    sy2 = sy1 + (dy2 - dy1)

    roi = canvas[dy1:dy2, dx1:dx2].astype(np.float32)
    fg = bgr[sy1:sy2, sx1:sx2].astype(np.float32)
    a = alpha[sy1:sy2, sx1:sx2, None]
    canvas[dy1:dy2, dx1:dx2] = np.clip(fg * a + roi * (1.0 - a), 0, 255).astype(np.uint8)


def draw_damage_occlusion(canvas: np.ndarray, box: tuple[int, int, int, int], rng: random.Random) -> None:
    """在怪物框附近/上方绘制带描边的伤害数字，模拟打怪遮挡。"""
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    # 常见经典橙黄/红/紫暴击色（BGR）
    palette = [
        (0, 140, 255),   # 橙黄普通伤害
        (0, 215, 255),   # 金黄
        (30, 50, 245),   # 红色暴击
        (255, 160, 220), # 粉紫
    ]
    n_hits = rng.randint(1, 2)
    for i in range(n_hits):
        text = str(rng.randint(12, 9999))
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = rng.uniform(0.55, max(0.75, min(1.35, bw / 65.0)))
        thickness = max(2, int(round(font_scale * 2.2)))
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)

        tx = int(cx - tw * 0.5 + rng.uniform(-bw * 0.28, bw * 0.28))
        ty = int(cy + th * 0.4 + rng.uniform(-bh * 0.45, bh * 0.25) - i * (th + 2))
        tx = max(0, min(canvas.shape[1] - tw - 2, tx))
        ty = max(th + 2, min(canvas.shape[0] - 2, ty))

        fill_col = rng.choice(palette)
        outline_col = (15, 15, 25)
        cv2.putText(canvas, text, (tx, ty), font, font_scale, outline_col, thickness + 3, cv2.LINE_AA)
        cv2.putText(canvas, text, (tx, ty), font, font_scale, fill_col, thickness, cv2.LINE_AA)


def draw_effect_occlusion(canvas: np.ndarray, box: tuple[int, int, int, int], rng: random.Random) -> None:
    """绘制局部半透明技能光效/遮挡块，提升局部遮挡鲁棒性。"""
    x1, y1, x2, y2 = box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    overlay = canvas.copy()
    alpha = rng.uniform(0.35, 0.78)
    kind = rng.choice(("streak", "circle", "rect"))
    color = rng.choice([
        (255, 255, 255),
        (160, 240, 255),
        (255, 210, 120),
        (120, 255, 180),
        (80, 100, 255),
    ])

    if kind == "streak":
        p1 = (rng.randint(x1 - 10, x2 + 10), rng.randint(y1 - 10, y2 + 10))
        p2 = (rng.randint(x1 - 10, x2 + 10), rng.randint(y1 - 10, y2 + 10))
        cv2.line(overlay, p1, p2, color, rng.randint(4, max(6, min(18, bw // 4))))
    elif kind == "circle":
        cx = rng.randint(x1, x2)
        cy = rng.randint(y1, y2)
        r = rng.randint(6, max(10, min(bw, bh) // 3))
        cv2.circle(overlay, (cx, cy), r, color, -1)
    else:
        rw = rng.randint(max(6, bw // 6), max(10, bw // 2))
        rh = rng.randint(max(6, bh // 6), max(10, bh // 2))
        rx = rng.randint(x1, max(x1, x2 - rw))
        ry = rng.randint(y1, max(y1, y2 - rh))
        cv2.rectangle(overlay, (rx, ry), (rx + rw, ry + rh), color, -1)

    cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0.0, dst=canvas)


def place_sprite_and_get_box(
    canvas: np.ndarray,
    sprite_core: np.ndarray,
    x: int,
    y: int,
    min_box_px: int = 12,
) -> tuple[int, int, int, int] | None:
    """根据粘贴位置和主体 core_mask 计算裁剪到画布内的紧凑 GT 框。"""
    ch, cw = canvas.shape[:2]
    nz = cv2.findNonZero(sprite_core)
    if nz is None:
        return None
    lx, ly, lw, lh = cv2.boundingRect(nz)
    gx1 = max(0, x + lx)
    gy1 = max(0, y + ly)
    gx2 = min(cw, x + lx + lw)
    gy2 = min(ch, y + ly + lh)
    if (gx2 - gx1) < min_box_px or (gy2 - gy1) < min_box_px:
        return None

    # 避免被画面边缘切得只剩一条边
    full_area = max(1, lw * lh)
    vis_area = (gx2 - gx1) * (gy2 - gy1)
    if vis_area / float(full_area) < 0.35:
        return None
    return (gx1, gy1, gx2, gy2)


def place_distractors(
    canvas: np.ndarray,
    distractors: list[SpriteAsset],
    args: argparse.Namespace,
    rng: random.Random,
    count: int,
) -> None:
    """贴入 count 个干扰物/道具（不打框）。"""
    for _ in range(count):
        d = rng.choice(distractors)
        d_bgr, d_alpha, _ = transform_sprite(
            d, rng,
            flip_prob=0.5,
            scale_range=(args.scale_min, args.scale_max),
            stretch_range=(0.94, 1.06),
            shear_max=0.06,
            flash_prob=0.0,
            fade_prob=0.1,
            min_fade_alpha=0.6,
        )
        sh, sw = d_bgr.shape[:2]
        x = rng.randint(-sw // 4, max(0, args.imgsz - sw // 2))
        y = rng.randint(-sh // 4, max(0, args.imgsz - sh // 2))
        alpha_blend(canvas, d_bgr, d_alpha, x, y)


def synthesize_one_image(
    monsters: list[SpriteAsset],
    distractors: list[SpriteAsset],
    bg_paths: list[Path],
    args: argparse.Namespace,
    rng: random.Random,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    canvas = sample_background(bg_paths, args.imgsz, args.imgsz, rng, allow_fake_bg=args.allow_fake_bg)

    # 负样本：纯背景 + 道具，0 只怪（输出空标签）
    if rng.random() < args.neg_prob:
        if distractors:
            place_distractors(canvas, distractors, args, rng, rng.randint(1, max(1, args.max_distractors)))
        return canvas, []

    # 先放少量负样本干扰物（不打框）
    if distractors and rng.random() < args.distractor_prob:
        n_dist = rng.randint(1, args.max_distractors)
        place_distractors(canvas, distractors, args, rng, n_dist)

    target_count = rng.randint(args.min_monsters, args.max_monsters)
    boxes: list[tuple[int, int, int, int]] = []

    for _ in range(target_count):
        placed = False
        for _attempt in range(12):
            m = rng.choice(monsters)
            m_bgr, m_alpha, m_core = transform_sprite(
                m, rng,
                flip_prob=0.5,
                scale_range=(args.scale_min, args.scale_max),
                stretch_range=(args.stretch_min, args.stretch_max),
                shear_max=args.shear_max,
                flash_prob=args.flash_prob,
                fade_prob=args.fade_prob,
                min_fade_alpha=args.min_fade_alpha,
            )
            sh, sw = m_bgr.shape[:2]
            if sw >= args.imgsz or sh >= args.imgsz:
                continue

            x = rng.randint(0, args.imgsz - sw)
            y = rng.randint(0, args.imgsz - sh)
            box = place_sprite_and_get_box(canvas, m_core, x, y, min_box_px=args.min_box_px)
            if box is None:
                continue

            if any(compute_iou(box, b) > args.max_iou for b in boxes):
                continue

            alpha_blend(canvas, m_bgr, m_alpha, x, y)

            # 伤害数字/技能光效遮挡（画在怪物图层之上）
            if rng.random() < args.damage_prob:
                draw_damage_occlusion(canvas, box, rng)
            if rng.random() < args.effect_prob:
                draw_effect_occlusion(canvas, box, rng)

            boxes.append(box)
            placed = True
            break
        if not placed:
            continue

    return canvas, boxes


def box_to_yolo_line(box: tuple[int, int, int, int], img_w: int, img_h: int, cls_id: int = 0) -> str:
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) * 0.5) / img_w
    cy = ((y1 + y2) * 0.5) / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def write_data_yaml(out_dir: Path) -> None:
    yaml_text = (
        f"path: {out_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "\n"
        "names:\n"
        "  0: monster\n"
    )
    (out_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="透明怪物 PNG -> YOLO 单类合成数据集生成器")
    p.add_argument("--monsters", type=Path, default=Path("raw\\monsters"), help="怪物透明 PNG 目录")
    p.add_argument("--bg", type=Path, default=Path("raw\\towns"), help="真实游戏无怪背景图目录")
    p.add_argument("--distractors", type=Path, default=Path("raw\\items"), help="可选：负样本干扰物 PNG 目录")
    p.add_argument("--out", type=Path, default=Path("datasets\\v3"), help="输出 YOLO 数据集目录")
    p.add_argument("--num", type=int, default=5000, help="生成总图片数（含 train + val）")
    p.add_argument("--val-ratio", type=float, default=0.15, help="验证集比例")
    p.add_argument("--imgsz", type=int, default=640, help="输出画布边长（正方形）")
    p.add_argument("--core-alpha", type=int, default=160, help="主体 bbox 透明度阈值（过滤弱发光光环）")
    p.add_argument("--min-monsters", type=int, default=3, help="每张图最少贴几只怪")
    p.add_argument("--max-monsters", type=int, default=12, help="每张图最多贴几只怪")
    p.add_argument("--min-box-px", type=int, default=12, help="有效框最小宽高像素")
    p.add_argument("--max-iou", type=float, default=0.45, help="怪物之间允许的最大 IoU")
    p.add_argument("--scale-min", type=float, default=0.82, help="最小缩放倍率")
    p.add_argument("--scale-max", type=float, default=1.18, help="最大缩放倍率")
    p.add_argument("--stretch-min", type=float, default=0.88, help="最小纵横比拉伸")
    p.add_argument("--stretch-max", type=float, default=1.12, help="最大纵横比拉伸")
    p.add_argument("--shear-max", type=float, default=0.12, help="最大仿射错切强度")
    p.add_argument("--flash-prob", type=float, default=0.22, help="受击闪白概率")
    p.add_argument("--fade-prob", type=float, default=0.20, help="半透明淡出概率")
    p.add_argument("--min-fade-alpha", type=float, default=0.35, help="淡出最低不透明度")
    p.add_argument("--damage-prob", type=float, default=0.35, help="伤害数字遮挡概率")
    p.add_argument("--effect-prob", type=float, default=0.25, help="技能特效遮挡概率")
    p.add_argument("--distractor-prob", type=float, default=0.75, help="贴入干扰物的图片比例")
    p.add_argument("--max-distractors", type=int, default=10, help="每张图最多贴几个干扰物")
    p.add_argument("--neg-prob", type=float, default=0.05, help="负样本概率：纯背景+道具、0只怪（空标签）")
    p.add_argument("--preview", type=int, default=20, help="导出几张带框预览图到 preview/ 目录")
    p.add_argument("--seed", type=int, default=42, help="随机种子")
    p.add_argument("--clean", action="store_true", help="生成前清空输出目录")
    p.add_argument("--allow-fake-bg", action="store_true", help="bg/ 为空时使用合成假背景（仅测试用）")
    p.add_argument("--ext", choices=("jpg", "png"), default="jpg", help="输出图片格式（jpg 体积小训练快）")
    return p.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    monster_paths = list_images(args.monsters, only_png=True)
    if not monster_paths:
        print(f"[错误] 在 {args.monsters} 下没有找到 PNG 怪物图片。")
        return 1

    monsters: list[SpriteAsset] = []
    for p in monster_paths:
        asset = load_sprite(p, core_alpha=args.core_alpha)
        if asset is not None:
            monsters.append(asset)
    if not monsters:
        print(f"[错误] {args.monsters} 中的 PNG 均未能有效加载。")
        return 1

    bg_paths = list_images(args.bg, only_png=False)
    if not bg_paths and not args.allow_fake_bg:
        print(f"[错误] 在 {args.bg} 下没有找到背景图。请放入真实地图截图，或加 --allow-fake-bg 先做测试。")
        return 1

    distractors: list[SpriteAsset] = []
    for p in list_images(args.distractors, only_png=True):
        asset = load_sprite(p, core_alpha=args.core_alpha)
        if asset is not None:
            distractors.append(asset)

    if args.clean and args.out.exists():
        shutil.rmtree(args.out)

    for split in ("train", "val"):
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)
    if args.preview > 0:
        (args.out / "preview").mkdir(parents=True, exist_ok=True)

    val_count = max(1, int(round(args.num * args.val_ratio))) if args.num > 1 else 0
    val_indices = set(rng.sample(range(args.num), val_count)) if val_count > 0 else set()

    save_params = [int(cv2.IMWRITE_JPEG_QUALITY), 92] if args.ext == "jpg" else []
    total_boxes = 0
    total_neg = 0
    preview_saved = 0

    print(
        f"开始合成: 怪物 {len(monsters)} 张 | 背景 {len(bg_paths)} 张 "
        f"| 干扰物 {len(distractors)} 张 | 目标 {args.num} 张 (train={args.num - val_count}, val={val_count})"
    )

    for idx in range(args.num):
        split = "val" if idx in val_indices else "train"
        canvas, boxes = synthesize_one_image(monsters, distractors, bg_paths, args, rng)
        stem = f"{idx:06d}"

        img_path = args.out / "images" / split / f"{stem}.{args.ext}"
        lbl_path = args.out / "labels" / split / f"{stem}.txt"

        imwrite_unicode(img_path, canvas, save_params)
        lines = [box_to_yolo_line(b, args.imgsz, args.imgsz, cls_id=0) for b in boxes]
        lbl_path.write_text("\n".join(lines), encoding="utf-8")
        total_boxes += len(boxes)
        if not boxes:
            total_neg += 1

        if preview_saved < args.preview:
            vis = canvas.copy()
            for (x1, y1, x2, y2) in boxes:
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
            imwrite_unicode(args.out / "preview" / f"preview_{preview_saved:02d}.jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            preview_saved += 1

        if (idx + 1) % max(1, args.num // 10) == 0 or (idx + 1) == args.num:
            print(f"  进度 {idx + 1}/{args.num} | 累计标注框 {total_boxes} | 负样本 {total_neg}")

    write_data_yaml(args.out)
    print(f"完成！数据集已输出至: {args.out.resolve()}")
    print(f"  负样本(空标签): {total_neg}/{args.num} ({total_neg / max(1, args.num) * 100:.1f}%)")
    print(f"  配置文件: {(args.out / 'data.yaml').resolve()}")
    if preview_saved:
        print(f"  带框预览: {(args.out / 'preview').resolve()} ({preview_saved} 张)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())