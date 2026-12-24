# -*- coding: utf-8 -*-
"""
pick_frames.py —— 从指定目录里挑选不相似的图片，复制到 <目录>/good。

检测内容：
  * 精确重复检测：SHA256 完全相同的图片只保留第一张，其余放入 bad；
  * pHash 疑似重复：64 位感知哈希汉明距离 ≤ 阈值视为疑似重复，放入 bad；
  * 分块 pHash 复筛：对全局 pHash 落在近似提示范围的图片，先做平移对齐，
    再按 3x3 分块计算 pHash；若分块平均汉明距离 ≤ 分块阈值，同样判为疑似重复；
  * 近似重复提示：汉明距离在 (阈值, 提示阈值] 且未通过分块 pHash 复筛的图片保留在候选池；
  * 分辨率检查：与期望分辨率（默认 1366x700）不一致判为问题图片；
  * 黑屏 / 异常截图：平均亮度过低、暗像素占比过高判为黑屏；
    过曝、近乎纯色、单一颜色占比过高判为异常截图；
  * 无法解码/损坏的图片判为问题图片。

输出：
  * <目录>/good：从正常候选中按画面差异挑选的图片（默认全部保留，--count 可限制）；
  * <目录>/bad：所有问题图片的原文件副本；
  * <目录>/review/<问题原因>/：审核证据目录：
      - 重复类问题（精确重复 / pHash疑似重复 / 近似重复提示）：提供 GIF 动画，
        在两张图片之间交替切换并标注文件名与原因；
      - 分辨率异常 / 黑屏 / 异常截图 / 损坏图片：复制对应问题图片单张截图即可证明。

用法（项目根目录下）：
    python src/pick_frames.py raw/v3/train
    python src/pick_frames.py raw/v3/train --count 100
    python src/pick_frames.py raw/v3/train --expected-size 1366x700
    python src/pick_frames.py raw/v3/train --expected-size none

原始图片不会被移动或删除，good / bad / review 中均为复制件或生成的证据文件。
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

COUNT = 0                  # 默认挑选数量（0 表示正常候选全部保留）
EXPECTED_SIZE = "1366x700"
PHASH_THRESHOLD = 6        # pHash 汉明距离 ≤ 该值判定为疑似重复（进入 bad）
PHASH_HINT = 12            # 汉明距离 ≤ 该值进入分块 pHash 复筛（未命中则给出近似重复提示）
BLOCK_ROWS, BLOCK_COLS = 3, 3  # 分块 pHash 的网格划分
BLOCK_PHASH_THRESHOLD = 15.0   # 对齐后分块 pHash 平均汉明距离 ≤ 该值判定为疑似重复
THUMB_W, THUMB_H = 64, 32

# 黑屏 / 异常截图阈值
BLACK_MEAN = 15.0          # 灰度均值低于该值判为黑屏
BLACK_DARK_RATIO = 0.90    # 灰度 < 10 的像素占比超过该值判为黑屏
OVEREXPOSED_MEAN = 245.0   # 灰度均值高于该值判为过曝
OVEREXPOSED_BRIGHT_RATIO = 0.90  # 灰度 > 245 的像素占比超过该值判为过曝
UNIFORM_STD = 5.0          # 像素标准差低于该值判为近乎纯色
DOMINANT_COLOR_RATIO = 0.95  # 单一灰度值占比超过该值判为异常纯色画面

# 重复证据 GIF
GIF_WIDTH = 720
GIF_DURATION_MS = 800
CJK_FONT_CANDIDATES = [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/System/Library/Fonts/PingFang.ttc",
]
CJK_FONT_PATH = next((p for p in CJK_FONT_CANDIDATES if Path(p).is_file()), None)

# review 下的问题原因子目录
REVIEW_DIR_EXACT = "精确重复"
REVIEW_DIR_PHASH = "pHash疑似重复"
REVIEW_DIR_NEAR = "近似重复提示"
REVIEW_DIR_RESOLUTION = "分辨率异常"
REVIEW_DIR_BLACK = "黑屏"
REVIEW_DIR_ABNORMAL = "异常截图"
REVIEW_DIR_CORRUPT = "损坏图片"

# 单个问题类别 -> review 子目录（重复类单独用 GIF 处理）
CATEGORY_TO_REVIEW_DIR = {
    "图片损坏/无法解码": REVIEW_DIR_CORRUPT,
    "分辨率不符合预期": REVIEW_DIR_RESOLUTION,
    "黑屏": REVIEW_DIR_BLACK,
    "异常截图": REVIEW_DIR_ABNORMAL,
}

CATEGORY_ORDER = [
    "图片损坏/无法解码",
    "分辨率不符合预期",
    "黑屏",
    "异常截图",
    "精确重复（SHA256 相同）",
    "pHash 疑似重复",
]


@dataclass
class FrameInfo:
    path: Path
    rel: str
    sha256: str = ""
    width: int = 0
    height: int = 0
    phash: int = 0
    feature: np.ndarray | None = None
    gray_mean: float = 0.0
    gray_std: float = 0.0
    color_std: float = 0.0
    dark_ratio: float = 0.0
    bright_ratio: float = 0.0
    dominant_ratio: float = 0.0
    problems: list[tuple[str, str]] = field(default_factory=list)

    def categories(self) -> list[str]:
        return [c for c, _ in self.problems]

    def problem_text(self) -> str:
        return "；".join(f"{c}：{d}" if d else c for c, d in self.problems)


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_expected_size(value: str) -> tuple[int, int] | None:
    text = (value or "").strip().lower()
    if text in ("", "none", "any", "off", "0"):
        return None
    m = re.fullmatch(r"(\d+)\s*[xX×*]\s*(\d+)", text)
    if not m:
        raise argparse.ArgumentTypeError("分辨率格式应为 宽x高，例如 1366x700；传 none 表示不检查")
    w, h = int(m.group(1)), int(m.group(2))
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("分辨率必须为正整数")
    return w, h


def copy_to_dir(src: Path, dest_dir: Path, src_sha: str | None = None) -> tuple[Path, bool]:
    """复制 src 到 dest_dir，重名且内容不同时自动加后缀；内容相同则跳过。
    返回 (目标路径, 是否新复制)。
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / src.name
    if dest.exists():
        if src_sha is not None and file_sha256(dest) == src_sha:
            return dest, False
        stem, suffix = src.stem, src.suffix
        i = 1
        while dest.exists():
            dest = dest_dir / f"{stem}_{i}{suffix}"
            i += 1
    shutil.copy2(src, dest)
    return dest, True


# ---------------------------------------------------------------------------
# 特征与哈希
# ---------------------------------------------------------------------------

def phash_from_gray(gray: np.ndarray) -> int:
    """64 位感知哈希：32x32 灰度 DCT 左上 8x8，与中位数比较得到 64 bit。"""
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8]
    bits = (dct > np.median(dct)).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def block_phash(gray: np.ndarray, rows: int = BLOCK_ROWS, cols: int = BLOCK_COLS) -> list[int]:
    """把灰度图分成 rows x cols 块，每块单独计算 64 位 pHash。"""
    h, w = gray.shape
    hashes: list[int] = []
    for r in range(rows):
        y0, y1 = int(h * r / rows), int(h * (r + 1) / rows)
        for c in range(cols):
            x0, x1 = int(w * c / cols), int(w * (c + 1) / cols)
            block = gray[y0:y1, x0:x1]
            if block.size == 0 or block.shape[0] < 2 or block.shape[1] < 2:
                return []
            hashes.append(phash_from_gray(block))
    return hashes


def aligned_block_phash_distance(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    """先通过相位相关估计平移并令 a 对齐到 b，再比较对应分块的 pHash 平均汉明距离。
    平移对齐让相机滚动导致的同场景偏移也能被分块 pHash 识别。
    """
    if gray_a.shape != gray_b.shape:
        gray_b = cv2.resize(
            gray_b, (gray_a.shape[1], gray_a.shape[0]), interpolation=cv2.INTER_AREA,
        )
    h, w = gray_a.shape
    dx = dy = 0.0
    try:
        (sx, sy), _ = cv2.phaseCorrelate(
            gray_a.astype(np.float32), gray_b.astype(np.float32),
        )
        if np.isfinite(sx) and np.isfinite(sy):
            # 超过画面 30% 的位移视为不可靠，不做平移
            if abs(sx) <= w * 0.3 and abs(sy) <= h * 0.3:
                dx, dy = float(sx), float(sy)
    except cv2.error:
        pass

    if abs(dx) >= 0.5 or abs(dy) >= 0.5:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        aligned = cv2.warpAffine(
            gray_a, M, (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
    else:
        aligned = gray_a

    hashes_a = block_phash(aligned)
    hashes_b = block_phash(gray_b)
    if not hashes_a or len(hashes_a) != len(hashes_b):
        return 65.0
    dists = [(x ^ y).bit_count() for x, y in zip(hashes_a, hashes_b)]
    return float(np.mean(dists))


def load_gray(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


def extract_feature(img: np.ndarray) -> np.ndarray:
    """缩略图 + HSV 颜色直方图特征，用于多样性选择。"""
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


# ---------------------------------------------------------------------------
# 图片分析
# ---------------------------------------------------------------------------

def analyze_image(path: Path, rel: str, expected_size: tuple[int, int] | None) -> FrameInfo:
    info = FrameInfo(path=path, rel=rel)
    data = path.read_bytes()
    info.sha256 = hashlib.sha256(data).hexdigest()

    img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        info.problems.append(("图片损坏/无法解码", "cv2.imdecode 返回空"))
        return info

    h, w = img.shape[:2]
    info.width, info.height = w, h

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    info.gray_mean = float(gray.mean())
    info.gray_std = float(gray.std())
    info.color_std = float(img.std())
    info.dark_ratio = float((gray < 10).mean())
    info.bright_ratio = float((gray > 245).mean())
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).reshape(-1)
    info.dominant_ratio = float(hist.max() / gray.size)
    info.phash = phash_from_gray(gray)
    info.feature = extract_feature(img)

    # 1) 分辨率检查
    if expected_size is not None and (w, h) != expected_size:
        ew, eh = expected_size
        info.problems.append(("分辨率不符合预期", f"实际 {w}x{h}，期望 {ew}x{eh}"))

    # 2) 黑屏 / 异常截图检查
    if info.gray_mean < BLACK_MEAN or info.dark_ratio > BLACK_DARK_RATIO:
        info.problems.append((
            "黑屏",
            f"平均亮度 {info.gray_mean:.1f}，暗像素占比 {info.dark_ratio:.1%}",
        ))
    else:
        abnormal = []
        if info.gray_mean > OVEREXPOSED_MEAN or info.bright_ratio > OVEREXPOSED_BRIGHT_RATIO:
            abnormal.append(
                f"过曝（平均亮度 {info.gray_mean:.1f}，亮像素占比 {info.bright_ratio:.1%}）"
            )
        if info.color_std < UNIFORM_STD:
            abnormal.append(f"画面近乎纯色（像素标准差 {info.color_std:.2f}）")
        if info.dominant_ratio > DOMINANT_COLOR_RATIO:
            abnormal.append(f"单一颜色占比 {info.dominant_ratio:.1%}")
        if abnormal:
            info.problems.append(("异常截图", "；".join(abnormal)))

    return info


# ---------------------------------------------------------------------------
# 多样性挑选
# ---------------------------------------------------------------------------

def pick_diverse(feats: np.ndarray, count: int) -> list[tuple[int, float | None]]:
    """贪心最远点采样。返回 [(下标, 与已选集合的最小特征距离 or None)]，按选中顺序。"""
    n = feats.shape[0]
    count = min(count, n)
    if count <= 0 or n == 0:
        return []
    mean = feats.mean(axis=0)
    first = int(np.argmin(np.linalg.norm(feats - mean, axis=1)))
    selected: list[tuple[int, float | None]] = [(first, None)]
    min_dist = np.linalg.norm(feats - feats[first], axis=1)

    while len(selected) < count:
        idx = int(np.argmax(min_dist))
        dist = float(min_dist[idx])
        selected.append((idx, dist))
        d = np.linalg.norm(feats - feats[idx], axis=1)
        min_dist = np.minimum(min_dist, d)
    return selected


# ---------------------------------------------------------------------------
# 审核证据（review）
# ---------------------------------------------------------------------------

_FONT_CACHE: dict[int, ImageFont.ImageFont] = {}


def _get_font(size: int) -> ImageFont.ImageFont:
    if size not in _FONT_CACHE:
        if CJK_FONT_PATH:
            _FONT_CACHE[size] = ImageFont.truetype(CJK_FONT_PATH, size)
        else:
            _FONT_CACHE[size] = ImageFont.load_default()
    return _FONT_CACHE[size]


def _load_rgb(path: Path) -> Image.Image | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        return None
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def _labeled_frame(
    img: Image.Image,
    caption: str,
    caption_color: tuple[int, int, int],
    width: int,
    height: int,
) -> Image.Image:
    """把图片缩放到统一宽度并加上顶部说明条。"""
    caption_h = 40
    if img is None:
        body = Image.new("RGB", (width, height), (50, 50, 50))
    else:
        w, h = img.size
        nh = max(1, int(round(h * width / w)))
        body = img.resize((width, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, caption_h + height), (28, 28, 28))
    draw = ImageDraw.Draw(canvas)
    font = _get_font(20)
    text = caption
    max_w = width - 24
    size = 20
    while size > 10 and draw.textlength(text, font=_get_font(size)) > max_w:
        size -= 1
    font = _get_font(size)
    if draw.textlength(text, font=font) > max_w:
        while len(text) > 4 and draw.textlength(text + "…", font=font) > max_w:
            text = text[:-1]
        text += "…"
    draw.text((12, 8), text, font=font, fill=caption_color)
    canvas.paste(body, (0, caption_h))
    return canvas


def _unique_gif_path(dest_dir: Path, stem: str) -> Path:
    dest = dest_dir / f"{stem}.gif"
    i = 1
    while dest.exists():
        dest = dest_dir / f"{stem}_{i}.gif"
        i += 1
    return dest


def make_compare_gif(
    ref: FrameInfo,
    dup: FrameInfo,
    out_dir: Path,
    ref_label: str,
    dup_label: str,
) -> Path:
    """生成两张图片交替闪烁的 GIF 证据，每帧标注文件名与原因。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    width = GIF_WIDTH
    ref_img = _load_rgb(ref.path)
    dup_img = _load_rgb(dup.path)

    # 统一高度（两张图片分辨率可能不同）
    heights = []
    for im in (ref_img, dup_img):
        if im is not None:
            w, h = im.size
            heights.append(max(1, int(round(h * width / w))))
    body_h = max(heights) if heights else int(width * 0.5)

    if CJK_FONT_PATH:
        ref_text = f"{ref_label}：{ref.rel}"
        dup_text = f"{dup_label}：{dup.rel}"
    else:
        ref_text = f"REF: {ref.rel}"
        dup_text = f"DUP: {dup.rel}"

    frames = [
        _labeled_frame(ref_img, ref_text, (130, 235, 130), width, body_h),
        _labeled_frame(dup_img, dup_text, (255, 175, 70), width, body_h),
    ]

    # 文件名使用被判定方的名字，方便和 bad 目录对应
    safe_stem = dup.rel.replace("/", "__").replace("\\", "__")
    if safe_stem.lower().endswith(Path(dup.rel).suffix.lower()):
        safe_stem = safe_stem[: -len(Path(dup.rel).suffix)]
    gif_path = _unique_gif_path(out_dir, safe_stem)
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=GIF_DURATION_MS,
        loop=0,
        optimize=True,
    )
    return gif_path


def build_review_dir(
    src_dir: Path,
    bad_dir: Path,
    bad_entries: list[FrameInfo],
    exact_dupes: list[tuple[FrameInfo, FrameInfo]],
    phash_dupes: list[tuple[FrameInfo, FrameInfo, int, float | None]],
    near_hints: list[tuple[FrameInfo, FrameInfo, int]],
) -> tuple[Path, dict[str, int]]:
    """生成 <目录>/review/<问题原因>/ 审核证据，返回 (review_dir, 各子目录文件数)。"""
    review_dir = src_dir / "review"
    if review_dir.exists():
        shutil.rmtree(review_dir)
    review_dir.mkdir(parents=True, exist_ok=True)

    # 清理旧版脚本生成的 bad/_review
    old_review = bad_dir / "_review"
    if old_review.exists():
        shutil.rmtree(old_review)

    counts: Counter = Counter()

    # 重复类问题：GIF 交替闪烁证据
    for dup, ref in exact_dupes:
        make_compare_gif(
            ref, dup, review_dir / REVIEW_DIR_EXACT,
            "参考（保留）", "精确重复（SHA256 相同）",
        )
        counts[REVIEW_DIR_EXACT] += 1

    for dup, ref, dist, block_dist in phash_dupes:
        if block_dist is None:
            dup_label = f"pHash 疑似重复（汉明距离 {dist}）"
        else:
            dup_label = (
                f"分块 pHash 疑似重复（全局 {dist}，"
                f"分块平均 {block_dist:.1f} ≤ {BLOCK_PHASH_THRESHOLD:g}）"
            )
        make_compare_gif(
            ref, dup, review_dir / REVIEW_DIR_PHASH,
            "参考（保留）", dup_label,
        )
        counts[REVIEW_DIR_PHASH] += 1

    for item, ref, dist in near_hints:
        make_compare_gif(
            ref, item, review_dir / REVIEW_DIR_NEAR,
            "参考", f"近似重复提示（汉明距离 {dist}）",
        )
        counts[REVIEW_DIR_NEAR] += 1

    # 其它问题（分辨率异常 / 黑屏 / 异常截图 / 损坏图片）：单张截图/原文件
    for info in bad_entries:
        seen_dirs: set[str] = set()
        for cat, _ in info.problems:
            sub = CATEGORY_TO_REVIEW_DIR.get(cat)
            if sub is None or sub in seen_dirs:
                continue
            seen_dirs.add(sub)
            _, copied = copy_to_dir(info.path, review_dir / sub, info.sha256 or None)
            if copied:
                counts[sub] += 1

    return review_dir, dict(counts)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="从指定目录挑选不相似的图片复制到 good，问题图片复制到 bad，并在 review 中生成审核证据"
    )
    parser.add_argument("src_dir", help="待筛选图片所在目录")
    parser.add_argument(
        "--count", type=int, default=COUNT,
        help=f"最多挑选多少张正常候选图片到 good（默认 {COUNT}；0 表示全部保留）",
    )
    parser.add_argument(
        "--expected-size", type=parse_expected_size, default=parse_expected_size(EXPECTED_SIZE),
        help=f"期望分辨率，格式 宽x高（默认 {EXPECTED_SIZE}；传 none 关闭检查）",
    )
    parser.add_argument(
        "--phash-threshold", type=int, default=PHASH_THRESHOLD,
        help=f"pHash 汉明距离 ≤ 该值判为疑似重复（默认 {PHASH_THRESHOLD}）",
    )
    parser.add_argument(
        "--phash-hint", type=int, default=PHASH_HINT,
        help=f"pHash 汉明距离 ≤ 该值进入分块 pHash 复筛（默认 {PHASH_HINT}）",
    )
    parser.add_argument(
        "--block-phash-threshold", type=float, default=BLOCK_PHASH_THRESHOLD,
        help=(
            "对齐后 3x3 分块 pHash 平均汉明距离 ≤ 该值判为疑似重复"
            f"（默认 {BLOCK_PHASH_THRESHOLD:g}）"
        ),
    )
    args = parser.parse_args()

    if args.count < 0:
        print("[启动失败] --count 不能小于 0。")
        return 2
    if args.phash_threshold < 0 or args.phash_hint < args.phash_threshold:
        print("[启动失败] 需满足 0 ≤ --phash-threshold ≤ --phash-hint。")
        return 2
    if args.block_phash_threshold < 0:
        print("[启动失败] --block-phash-threshold 不能小于 0。")
        return 2

    src_dir = Path(args.src_dir).expanduser()
    if not src_dir.is_absolute():
        src_dir = PROJECT_ROOT / src_dir
    src_dir = src_dir.resolve()
    if not src_dir.is_dir():
        print(f"[启动失败] 找不到目录：{src_dir}")
        return 2

    good_dir = src_dir / "good"
    bad_dir = src_dir / "bad"
    review_dir = src_dir / "review"
    excluded = {good_dir.resolve(), bad_dir.resolve(), review_dir.resolve()}

    images: list[Path] = []
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMG_EXTS:
            continue
        rp = p.resolve()
        if any(ex in rp.parents for ex in excluded):
            continue
        images.append(p)

    print(f"[扫描] 目录：{src_dir}", flush=True)
    print(f"[扫描] 找到 {len(images)} 张图片（已跳过 good / bad / review）", flush=True)
    if not images:
        print("[启动失败] 指定目录下没有找到图片。")
        return 2

    healthy: list[FrameInfo] = []
    bad_entries: list[FrameInfo] = []
    exact_dupes: list[tuple[FrameInfo, FrameInfo]] = []
    phash_dupes: list[tuple[FrameInfo, FrameInfo, int, float | None]] = []
    near_hints: list[tuple[FrameInfo, FrameInfo, int]] = []

    accepted_sha: dict[str, FrameInfo] = {}
    reps: list[FrameInfo] = []

    for i, path in enumerate(images, 1):
        rel = path.relative_to(src_dir).as_posix()
        info = analyze_image(path, rel, args.expected_size)

        if info.problems:
            # 本身就有问题（无法解码 / 分辨率 / 黑屏 / 异常截图）
            bad_entries.append(info)
        elif info.sha256 in accepted_sha:
            # SHA256 完全相同：精确重复
            first = accepted_sha[info.sha256]
            info.problems.append((
                "精确重复（SHA256 相同）",
                f"与 {first.rel} 内容完全相同",
            ))
            bad_entries.append(info)
            exact_dupes.append((info, first))
        else:
            # 与已接受的正常候选比较全局 pHash，同时收集处于提示范围内的参考图用于分块复筛
            closest: FrameInfo | None = None
            closest_dist = 65
            near_refs: list[tuple[int, FrameInfo]] = []
            for ref in reps:
                d = (info.phash ^ ref.phash).bit_count()
                if d < closest_dist:
                    closest, closest_dist = ref, d
                if d <= args.phash_hint:
                    near_refs.append((d, ref))
            if closest is not None and closest_dist <= args.phash_threshold:
                info.problems.append((
                    "pHash 疑似重复",
                    f"与 {closest.rel} 的 pHash 汉明距离 {closest_dist}（阈值 {args.phash_threshold}）",
                ))
                bad_entries.append(info)
                phash_dupes.append((info, closest, closest_dist, None))
            else:
                # 全局 pHash 没判重，但处于提示范围：用对齐后的分块 pHash 再次过滤
                block_hit: tuple[FrameInfo, int, float] | None = None
                if near_refs:
                    near_refs.sort(key=lambda item: item[0])
                    cand_gray = load_gray(path)
                    if cand_gray is not None:
                        for gd, ref in near_refs:
                            ref_gray = load_gray(ref.path)
                            if ref_gray is None:
                                continue
                            block_mean = aligned_block_phash_distance(cand_gray, ref_gray)
                            if block_mean <= args.block_phash_threshold:
                                block_hit = (ref, gd, block_mean)
                                break
                if block_hit is not None:
                    ref, gd, block_mean = block_hit
                    info.problems.append((
                        "pHash 疑似重复",
                        (
                            f"与 {ref.rel} 的全局 pHash 汉明距离 {gd}"
                            f"（阈值 {args.phash_threshold}），"
                            f"分块 pHash 平均汉明距离 {block_mean:.1f}"
                            f"（阈值 {args.block_phash_threshold:g}）"
                        ),
                    ))
                    bad_entries.append(info)
                    phash_dupes.append((info, ref, gd, block_mean))
                else:
                    if closest is not None and closest_dist <= args.phash_hint:
                        near_hints.append((info, closest, closest_dist))
                    healthy.append(info)
                    accepted_sha[info.sha256] = info
                    reps.append(info)

        if i % 200 == 0:
            print(f"[分析] 已处理 {i}/{len(images)}", flush=True)

    print(
        f"[分析] 扫描 {len(images)} 张，正常候选 {len(healthy)} 张，问题图片 {len(bad_entries)} 张",
        flush=True,
    )

    # 多样性挑选
    if healthy:
        matrix = np.stack([info.feature for info in healthy])
        target = len(healthy) if args.count == 0 else args.count
        picked = pick_diverse(matrix, target)
        selected = [(healthy[idx], dist) for idx, dist in picked]
    else:
        selected = []

    # 复制 good / bad
    good_new = 0
    for info, _ in selected:
        _, copied = copy_to_dir(info.path, good_dir, info.sha256)
        good_new += int(copied)

    bad_new = 0
    for info in bad_entries:
        _, copied = copy_to_dir(info.path, bad_dir, info.sha256 or None)
        bad_new += int(copied)

    # 审核证据目录
    review_dir, review_counts = build_review_dir(
        src_dir=src_dir,
        bad_dir=bad_dir,
        bad_entries=bad_entries,
        exact_dupes=exact_dupes,
        phash_dupes=phash_dupes,
        near_hints=near_hints,
    )

    # 终端摘要
    cat_counter: Counter = Counter()
    for info in bad_entries:
        for c in set(info.categories()):
            cat_counter[c] += 1

    print("=" * 60)
    print(f"[完成] 入选 good：{len(selected)} 张  ->  {good_dir}（新复制 {good_new} 张）")
    print(f"[完成] 问题 bad：{len(bad_entries)} 张  ->  {bad_dir}（新复制 {bad_new} 张）")
    if cat_counter:
        print("[问题分类]")
        for c in CATEGORY_ORDER:
            if cat_counter.get(c):
                print(f"  - {c}: {cat_counter[c]}")
        for c, v in cat_counter.items():
            if c not in CATEGORY_ORDER:
                print(f"  - {c}: {v}")
    review_dirs = [
        REVIEW_DIR_EXACT, REVIEW_DIR_PHASH, REVIEW_DIR_NEAR,
        REVIEW_DIR_RESOLUTION, REVIEW_DIR_BLACK, REVIEW_DIR_ABNORMAL, REVIEW_DIR_CORRUPT,
    ]
    print(f"[审核] review 目录：{review_dir}")
    for name in review_dirs:
        if review_counts.get(name):
            unit = "个 GIF" if name in (REVIEW_DIR_EXACT, REVIEW_DIR_PHASH, REVIEW_DIR_NEAR) else "张"
            print(f"  - {name}: {review_counts[name]} {unit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
