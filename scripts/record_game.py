# -*- coding: utf-8 -*-
"""
record_game.py —— 录制游戏画面（启动即自动录制；游戏不在前台自动暂停，回到前台自动继续）

参考 C:\\Web\\maplestory-classic-fsd\\auto_grind\\collect_images.py 编写，
抓屏核心复用同目录下的 game_capture.py（复制自原项目 vision.py 的 ScreenCapturer）。

录制逻辑：
  * 脚本一启动就进入“录制中”：只要游戏窗口在前台，就立刻拍第 1 张，之后每隔 --interval 秒 1 张；
  * 游戏不在前台、窗口最小化、客户区尺寸不对、抓屏暂时失败 -> 自动暂停，不拍画面，也不退出；
  * 游戏回到前台且能正常抓屏 -> 自动恢复，恢复瞬间立刻补拍当前画面，然后继续按间隔拍；
  * 结束时在运行脚本的终端窗口按 Ctrl+C（自动关闭抓屏设备并打印本次共保存多少张）。

保存内容：
  * 默认先抓完整游戏客户区（1366x768，不含标题栏/边框），再裁剪出 0 0 1366 700 区域保存；
  * 文件名带毫秒时间戳：<项目根目录>/raw/frame_20261221_143501_123.png；
  * 可用 --roi X Y W H 改裁剪区域。

运行（项目根目录下）：
    python scripts\\record_game.py

可选参数：
    --out-dir raw              换保存目录（默认 项目根目录/raw）
    --interval 1.0             换采集间隔秒数（默认 1.0 秒）
    --roi 0 0 1366 700         只保存该矩形区域（客户区坐标，默认 0 0 1366 700）
    --title 冒险岛怀旧服        游戏窗口标题关键字
    --backend auto             auto / dxcam / mss
    --output-index 0           游戏所在显示器编号
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2

from game_capture import (
    CAPTURE_BACKEND,
    CAPTURE_OUTPUT_INDEX,
    EXPECTED_CLIENT_SIZE,
    WINDOW_TITLE_KEYWORD,
    ScreenCapturer,
)

# ---- 可按需修改的常量 ----
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = PROJECT_ROOT / "raw"
DEFAULT_INTERVAL_SEC = 2.0
DEFAULT_ROI = (0, 0, 1366, 700)  # 默认裁剪区域（客户区坐标 X, Y, W, H），去掉底部 68 像素
STATUS_POLL_SEC = 0.1          # 每 20ms 检查一次“游戏是否在前台 / 是否到拍摄时间”，CPU 占用可忽略
RETRY_AFTER_FAILURE_SEC = 1   # 前台是游戏但抓屏失败（如窗口被拉伸）时，隔多久自动重试


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="启动即录：游戏在前台时按间隔保存画面；离开前台自动暂停、回来自动继续；Ctrl+C 结束"
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="图片保存目录（默认 项目根目录/raw）")
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_SEC, help="采集间隔秒数（默认 1.0）")
    parser.add_argument(
        "--roi",
        nargs=4,
        type=int,
        metavar=("X", "Y", "W", "H"),
        default=DEFAULT_ROI,
        help="只保存客户区内该矩形区域（默认 %d %d %d %d）" % DEFAULT_ROI,
    )
    parser.add_argument("--title", default=WINDOW_TITLE_KEYWORD, help="游戏窗口标题关键字（默认 %(default)s）")
    parser.add_argument("--backend", default=CAPTURE_BACKEND, choices=["auto", "dxcam", "mss"], help="抓屏后端（默认 auto）")
    parser.add_argument("--output-index", type=int, default=CAPTURE_OUTPUT_INDEX, help="游戏所在显示器编号（默认 0）")
    return parser.parse_args()


def next_image_path(out_dir: Path) -> Path:
    """生成不重复的文件名：frame_年月日_时分秒_毫秒.png。"""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    path = out_dir / f"frame_{stamp}.png"
    suffix = 1
    while path.exists():
        path = out_dir / f"frame_{stamp}_{suffix}.png"
        suffix += 1
    return path


def main() -> int:
    args = parse_args()
    interval = float(args.interval)
    if interval <= 0:
        print("[启动失败] --interval 必须大于 0 秒。")
        return 2

    out_dir = Path(args.out_dir).expanduser()
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    roi = tuple(args.roi)
    client_w, client_h = EXPECTED_CLIENT_SIZE
    rx, ry, rw, rh = roi
    if rw <= 0 or rh <= 0 or rx < 0 or ry < 0 or rx + rw > client_w or ry + rh > client_h:
        print(f"[启动失败] --roi {rx} {ry} {rw} {rh} 超出客户区范围 {client_w}x{client_h}。")
        return 2
    save_w, save_h = rw, rh

    try:
        capturer = ScreenCapturer(
            window_title_keyword=args.title,
            expected_client_size=EXPECTED_CLIENT_SIZE,
            backend=args.backend,
            output_index=args.output_index,
        )
    except Exception as exc:
        print(f"[启动失败] 抓屏初始化失败：{type(exc).__name__}: {exc}")
        return 2

    print("=" * 72)
    print("[record_game] 只截屏，不会向游戏发送任何按键。")
    print(f"[record_game] 保存目录：{out_dir}")
    print(f"[record_game] 保存区域：客户区裁剪 roi={roi}  ->  每张 {save_w} x {save_h} 像素")
    print(f"[record_game] 录制节奏：游戏在前台时，每 {interval:g} 秒 1 张")
    print("[record_game] 启动即自动录制；游戏不在前台/最小化/抓屏失败会自动暂停，回到前台自动恢复，无需按任何键。")
    print("[record_game] 结束录制：在运行本脚本的终端窗口按 Ctrl+C。")
    print("=" * 72, flush=True)

    paused = False              # False = 正常录制中；True = 因某种原因暂停，等待自动恢复
    pause_reason = ""
    next_capture_at = time.perf_counter()   # 首个可拍摄时刻：现在就拍
    retry_after = 0.0                        # 抓屏失败后的下次重试时间
    total_saved = 0

    try:
        while True:
            now = time.perf_counter()

            # ---- 1. 前台不是游戏：暂停；刚离开前台时打印一次原因 ----
            if not capturer.is_foreground():
                if not paused:
                    print("\n[record_game] 录制已暂停：游戏窗口不在前台。（切回游戏后会自动继续，无需按键；Ctrl+C 退出）", flush=True)
                elif pause_reason != "background":
                    print("\n[record_game] 录制已暂停：游戏窗口不在前台。", flush=True)
                paused = True
                pause_reason = "background"
                next_capture_at = 0.0       # 标记“恢复后的第一帧要立刻拍”
                time.sleep(STATUS_POLL_SEC)
                continue

            # ---- 2. 游戏已在前台。若刚从暂停恢复，把拍摄时间设为“现在” ----
            if next_capture_at == 0.0:
                next_capture_at = now

            # ---- 3. 没到拍摄时间，或抓屏失败后的冷却期未到：继续等 ----
            if now < next_capture_at or now < retry_after:
                time.sleep(STATUS_POLL_SEC)
                continue

            # ---- 4. 到点：抓屏 ->（可选裁剪）-> 存 PNG；任何一步失败都只暂停、不退出 ----
            try:
                frame = capturer.grab(require_foreground=True)
                frame = frame[ry:ry + rh, rx:rx + rw]
                if frame.shape[0] != save_h or frame.shape[1] != save_w:
                    raise RuntimeError(
                        f"画面尺寸 {frame.shape[1]}x{frame.shape[0]} 与预期的 {save_w}x{save_h} 不符。"
                    )
                out_path = next_image_path(out_dir)
                if not cv2.imwrite(str(out_path), frame):
                    raise RuntimeError(f"写入图片失败：{out_path}（请检查磁盘空间/目录权限）")
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                if not paused or pause_reason != reason:
                    print(f"\n[record_game] 录制已暂停（其他原因）：{reason}", flush=True)
                    print(f"[record_game] 每 {RETRY_AFTER_FAILURE_SEC:g} 秒自动重试；问题解除后会自动继续录制，Ctrl+C 退出。", flush=True)
                paused = True
                pause_reason = reason
                retry_after = time.perf_counter() + RETRY_AFTER_FAILURE_SEC
                continue

            # ---- 5. 拍摄成功 ----
            total_saved += 1
            if paused:
                print(f"[record_game] 已自动恢复录制（此前累计已保存 {total_saved - 1} 张），继续每 {interval:g} 秒 1 张。", flush=True)
            paused = False
            pause_reason = ""
            retry_after = 0.0
            print(f"[采集 #{total_saved:04d}] {out_path.name}  ({save_w}x{save_h})", flush=True)
            next_capture_at = time.perf_counter() + interval

            time.sleep(STATUS_POLL_SEC)
    except KeyboardInterrupt:
        print(f"\n[record_game] Ctrl+C 结束录制。本次共保存 {total_saved} 张 -> {out_dir}", flush=True)
    finally:
        capturer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
