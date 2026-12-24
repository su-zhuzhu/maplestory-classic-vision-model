# -*- coding: utf-8 -*-
"""
split_session.py —— 将指定目录内的游戏截图按左上角小地图标题的地图名称分割为多个 session。

做法：
  * 按文件名排序（frame_YYYYMMDD_HHMMSS_mmm.png 的时间顺序）读取指定目录内图片；
  * 参考 maplestory-classic-fsd/scripts/minimap_name.py：裁剪画面左上角小地图标题区
    (x<170, y<74)，屏蔽顶部按钮栏(y<24)，用 RapidOCR 识别最下面一行文字作为地图名称；
  * 相邻图片地图名称相同则归入同一个 session，地图名称变化则开始新的 session；
  * 在指定目录的上层目录新建 session_N 目录并把图片复制进去，N 从已有最大 session 编号 +1 开始
    （没有已有 session 时从 session_1 开始），不会覆盖已有 session。

用法（项目根目录下）：
    python scripts/split_session.py raw/v3/images
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import unicodedata
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
MIN_SCORE = 0.45

_BAD_FILENAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
_SESSION_DIR_RE = re.compile(r"^session_(\d+)$")


def sanitize_map_name(name: str | None) -> str | None:
    if not name:
        return None
    s = unicodedata.normalize("NFKC", str(name))
    s = re.sub(r"\s+", "", s)                  # OCR 常在中文/数字间插空格
    # 游戏像素字体常把地图名末尾数字 1 识别成 !；统一纠正后 射手训练场! -> 射手训练场1
    s = re.sub(r"[!！]+$", "1", s)
    s = _BAD_FILENAME.sub("", s).strip("._")
    return s or None


class MinimapNameReader:
    """小地图标题地图名 OCR（逻辑与 maplestory-classic-fsd/scripts/minimap_name.py 一致）。"""

    def __init__(self, *, min_score: float = MIN_SCORE, use_dml: bool = True) -> None:
        self.min_score = float(min_score)
        self.use_dml = bool(use_dml)
        self._engine = None
        self.provider = "CPU"
        self.error: str | None = None
        self.last_error: str | None = None

    def _ensure_engine(self) -> bool:
        if self._engine is not None:
            return True
        if self.error is not None:
            return False
        try:
            from rapidocr_onnxruntime import RapidOCR
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            return False
        kwargs: dict = {}
        try:
            import onnxruntime as ort
            if self.use_dml and sys.platform == "win32" and "DmlExecutionProvider" in ort.get_available_providers():
                # rapidocr_onnxruntime 1.4.x 会为 det/cls/rec 各自创建 ONNX 会话，
                # 三个都开启 DirectML；检测通过后自动回退 CPU。
                kwargs = {
                    "det_use_dml": True,
                    "cls_use_dml": True,
                    "rec_use_dml": True,
                }
                self.provider = "DirectML (DmlExecutionProvider)"
        except Exception:
            kwargs = {}
        try:
            self._engine = RapidOCR(**kwargs)
            print(f"[OCR] 推理后端：{self.provider}", flush=True)
            return True
        except Exception as exc:
            # DirectML 会话创建失败时退回 CPU 重试
            if kwargs:
                try:
                    self._engine = RapidOCR()
                    self.provider = "CPU (DirectML 初始化失败，已回退)"
                    print(f"[OCR] {self.provider}：{type(exc).__name__}: {exc}", flush=True)
                    return True
                except Exception as exc2:
                    exc = exc2
            self.error = f"{type(exc).__name__}: {exc}"
            return False

    def read(self, frame_bgr) -> str | None:
        """返回规范化地图名；本帧 OCR 失败/无有效文字返回 None。"""
        if frame_bgr is None or getattr(frame_bgr, "ndim", 0) < 2 or not self._ensure_engine():
            return None
        try:
            h, w = frame_bgr.shape[:2]
            crop = frame_bgr[0:min(74, h), 0:min(170, w)]
            if hasattr(crop, "copy"):
                crop = crop.copy()
            # 清空按钮栏（y<24）避免“小地图/大地图”干扰；保留地区名+地图名两行
            crop[0:min(24, crop.shape[0]), :] = 0
            result, _elapse = self._engine(crop)
            rows: list[dict] = []
            for item in result or []:
                try:
                    box, text, score = item[0], str(item[1]), float(item[2])
                    xs = [float(p[0]) for p in box]
                    ys = [float(p[1]) for p in box]
                except Exception:
                    continue
                if score < self.min_score:
                    continue
                clean = sanitize_map_name(text)
                if not clean:
                    continue
                top, bottom, left, right = min(ys), max(ys), min(xs), max(xs)
                if bottom <= 24 or top >= 70 or bottom - top < 3:
                    continue
                cy = (top + bottom) / 2.0
                placed = False
                for row in rows:
                    if abs(cy - row["cy"]) <= max(5.0, 0.55 * max(bottom - top, row["h"])):
                        row["items"].append((left, clean))
                        row["cy"] = (row["cy"] * row["n"] + cy) / (row["n"] + 1)
                        row["n"] += 1
                        row["h"] = max(row["h"], bottom - top)
                        placed = True
                        break
                if not placed:
                    rows.append({"cy": cy, "h": bottom - top, "n": 1, "items": [(left, clean)]})
            if not rows:
                return None
            bottom_row = max(rows, key=lambda r: r["cy"])
            text = "".join(t for _x, t in sorted(bottom_row["items"], key=lambda it: it[0]))
            self.last_error = None
            return sanitize_map_name(text)
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None


def load_image(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def read_map_names(
    files: list[Path],
    *,
    min_score: float,
    use_dml: bool = True,
) -> tuple[list[str], int, int]:
    """逐帧 OCR 得到地图名列表，返回 (地图名列表, OCR 次数, OCR 失败次数)。"""
    reader = MinimapNameReader(min_score=min_score, use_dml=use_dml)
    names: list[str | None] = []
    last_name: str | None = None
    ocr_calls = 0
    misses = 0

    for i, path in enumerate(files, 1):
        frame = load_image(path)
        if frame is None:
            names.append(None)
            continue

        ocr_calls += 1
        name = reader.read(frame)
        if name is None:
            misses += 1
            if reader.error:
                print(f"[启动失败] RapidOCR 初始化失败：{reader.error}")
                return [], 0, 0
            if reader.last_error:
                print(f"[OCR 错误] {path.name}: {reader.last_error}")
            name = last_name          # OCR 偶发失败时沿用上一帧地图
        else:
            last_name = name

        names.append(name)

        if i % 50 == 0 or i == len(files):
            print(
                f"[识别] {i}/{len(files)}（OCR {ocr_calls} 次，失败 {misses} 次）",
                flush=True,
            )

    # 开头若 OCR 全部失败，用第一个成功识别出的地图名回填
    first_known = next((n for n in names if n), None)
    fallback = first_known or "未知地图"
    final_names = [n or fallback for n in names]
    return final_names, ocr_calls, misses


def build_sessions(files: list[Path], names: list[str]) -> list[dict]:
    """按相邻图片地图名切分 session：地图名变化即开始新 session。"""
    sessions: list[dict] = []
    for path, name in zip(files, names):
        if not sessions or sessions[-1]["map_name"] != name:
            sessions.append({"map_name": name, "files": []})
        sessions[-1]["files"].append(path)
    return sessions


def main() -> int:
    parser = argparse.ArgumentParser(
        description="按左上角小地图标题的地图名称把截图分割为 session_1、session_2 ... 目录"
    )
    parser.add_argument("src_dir", help="待分割截图的目录")
    parser.add_argument(
        "--out-root", default=None,
        help="session 输出根目录（默认：指定目录的上层目录）",
    )
    parser.add_argument(
        "--min-score", type=float, default=MIN_SCORE,
        help=f"OCR 文字置信度下限（默认 {MIN_SCORE}）",
    )
    parser.add_argument(
        "--cpu", action="store_true",
        help="强制使用 CPU 推理（默认在 Windows 且 onnxruntime 提供 DmlExecutionProvider 时使用 DirectML）",
    )
    args = parser.parse_args()

    src_dir = Path(args.src_dir).expanduser()
    if not src_dir.is_absolute():
        src_dir = PROJECT_ROOT / src_dir
    src_dir = src_dir.resolve()
    if not src_dir.is_dir():
        print(f"[启动失败] 找不到目录：{src_dir}")
        return 2

    if args.out_root:
        out_root = Path(args.out_root).expanduser()
        if not out_root.is_absolute():
            out_root = PROJECT_ROOT / out_root
        out_root = out_root.resolve()
    else:
        out_root = src_dir.parent

    files = sorted(
        p for p in src_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    print(f"[扫描] 目录：{src_dir}", flush=True)
    print(f"[扫描] 找到 {len(files)} 张图片，输出根目录：{out_root}", flush=True)
    if not files:
        print("[启动失败] 指定目录下没有找到图片。")
        return 2

    existing_nums = [
        int(m.group(1))
        for p in (out_root.iterdir() if out_root.is_dir() else [])
        if p.is_dir() and (m := _SESSION_DIR_RE.fullmatch(p.name))
    ]
    start_idx = max(existing_nums, default=0) + 1
    if existing_nums:
        print(f"[编号] 已有最大 session_{max(existing_nums)}，本次从 session_{start_idx} 开始", flush=True)
    out_root.mkdir(parents=True, exist_ok=True)

    names_per_file, ocr_calls, misses = read_map_names(
        files,
        min_score=args.min_score,
        use_dml=not args.cpu,
    )
    if not names_per_file:
        return 2

    sessions = build_sessions(files, names_per_file)
    print("=" * 60)
    print(
        f"[识别完成] 共 {len(files)} 张，OCR {ocr_calls} 次，OCR 失败 {misses} 次，"
        f"切分为 {len(sessions)} 个 session"
    )
    total = 0
    for idx, sess in enumerate(sessions, start_idx):
        dest_dir = out_root / f"session_{idx}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_names: set[str] = set()
        for src_path in sess["files"]:
            dest = dest_dir / src_path.name
            if dest.name in dest_names or dest.exists():
                stem, suffix = src_path.stem, src_path.suffix
                k = 1
                while dest.exists() or dest.name in dest_names:
                    dest = dest_dir / f"{stem}_{k}{suffix}"
                    k += 1
            dest_names.add(dest.name)
            shutil.copy2(src_path, dest)
        total += len(sess["files"])
        print(
            f"  session_{idx}: {sess['map_name']}  ({len(sess['files'])} 张)  ->  {dest_dir}"
        )
    last_idx = start_idx + len(sessions) - 1
    print(f"[完成] 已复制 {total} 张图片到 {out_root}/session_{start_idx}..session_{last_idx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
