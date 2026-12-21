# -*- coding: utf-8 -*-
"""
game_capture.py —— 游戏窗口抓屏核心组件

复制自 C:\\Web\\maplestory-classic-fsd\\auto_grind\\vision.py 的 ScreenCapturer，
去掉了对原项目 config.py 的依赖，所有参数集中在本文件顶部 / 构造函数里。

功能：
  * 用 Win32 API 定位标题包含 WINDOW_TITLE_KEYWORD 的可见游戏窗口；
  * 只截取窗口客户区（不含标题栏/边框），并校验客户区尺寸与 EXPECTED_CLIENT_SIZE 一致；
  * dxcam（DXGI 桌面复制，快）优先，不可用时自动退回 mss（GDI，兼容性好，慢）；
  * grab() 返回客户区完整画面的 BGR uint8 数组，形状 (768, 1366, 3)。
"""

from __future__ import annotations

import ctypes
import time
from ctypes import wintypes

import numpy as np

# ---- 可按需修改的默认常量 ----
WINDOW_TITLE_KEYWORD = "冒险岛怀旧服"   # 用标题关键字定位游戏窗口
EXPECTED_CLIENT_SIZE = (1366, 768)      # 客户区必须正好是这个尺寸，否则报错暂停
CAPTURE_BACKEND = "auto"                # "auto" = dxcam 优先 / mss 兜底；也可强制 "dxcam" 或 "mss"
CAPTURE_OUTPUT_INDEX = 0                # 游戏所在显示器编号（单显示器保持 0）
CAPTURE_FRAME_TIMEOUT_SEC = 0.2         # dxcam 没有新画面时最多等多久（秒）
CAPTURE_POLL_SEC = 0.0005               # 等新画面时的轮询间隔


class ScreenCapturer:
    """定位游戏窗口客户区，并以显示器物理像素抓取完整客户区画面。"""

    def __init__(
        self,
        window_title_keyword: str = WINDOW_TITLE_KEYWORD,
        expected_client_size: tuple[int, int] = EXPECTED_CLIENT_SIZE,
        backend: str = CAPTURE_BACKEND,
        output_index: int = CAPTURE_OUTPUT_INDEX,
    ) -> None:
        self.window_title_keyword = window_title_keyword
        self.expected_client_size = tuple(expected_client_size)
        self._enable_dpi_awareness()
        self._user32 = ctypes.windll.user32
        self._hwnd: int | None = None
        self._dxcam = None
        self._sct = None
        self._last_dx_frame: np.ndarray | None = None
        self._next_window_search_at = 0.0

        preferred = str(backend).lower()
        if preferred not in ("auto", "dxcam", "mss"):
            raise RuntimeError(f"采集后端 {backend!r} 无效，只能是 'auto' / 'dxcam' / 'mss'。")

        if preferred in ("auto", "dxcam"):
            try:
                import dxcam  # 延迟导入：没装 dxcam 时 auto 仍可退回 mss

                self._dxcam = dxcam.create(output_idx=int(output_index), output_color="BGR")
                if self._dxcam is None:
                    raise RuntimeError("dxcam.create() 返回空，可能没有可用的显示输出")
                self.backend_name = "dxcam"
            except Exception as exc:
                self._dxcam = None
                if preferred == "dxcam":
                    raise RuntimeError(
                        "已强制使用 dxcam，但初始化失败。\n"
                        f"  原始错误：{type(exc).__name__}: {exc}\n"
                        "  请执行 python -m pip install dxcam，或把 --backend 改成 mss。"
                    ) from exc
                print(f"[game_capture] dxcam 不可用（{type(exc).__name__}: {exc}），自动退回较慢的 mss 抓屏。", flush=True)
        if self._dxcam is None:
            import mss

            self._sct = mss.MSS()
            self.backend_name = "mss"
        print(f"[game_capture] 屏幕采集后端          : {self.backend_name}", flush=True)

    @staticmethod
    def _enable_dpi_awareness() -> None:
        """告诉 Windows：我们要的是物理像素，不要系统缩放后的虚坐标。"""
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass

    def _find_game_window(self) -> int:
        keyword = self.window_title_keyword
        found: list[int] = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def _callback(hwnd, _lparam):
            if self._user32.IsWindowVisible(hwnd):
                length = self._user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    self._user32.GetWindowTextW(hwnd, buf, length + 1)
                    if keyword in buf.value:
                        found.append(hwnd)
            return True

        self._user32.EnumWindows(_callback, 0)
        if not found:
            raise RuntimeError(
                f"没有找到标题包含“{keyword}”的游戏窗口。\n"
                f"  请先启动游戏并保持窗口可见；若游戏标题变了，可用 --title 指定关键字。"
            )
        return int(found[0])

    def _ensure_hwnd(self, throttle_failure: bool = False) -> int:
        if self._hwnd is None or not self._user32.IsWindow(self._hwnd):
            now = time.perf_counter()
            if throttle_failure and now < self._next_window_search_at:
                raise RuntimeError("游戏窗口尚未就绪（等待下次重新查找）。")
            try:
                self._hwnd = self._find_game_window()
            except Exception:
                # 找不到窗口时别每 20ms 枚举一次所有窗口：0.5 秒后再找
                self._next_window_search_at = now + 0.5
                raise
        return self._hwnd

    def is_foreground(self) -> bool:
        """当前最前台窗口是否是找到的那个游戏窗口（找不到窗口时返回 False）。"""
        try:
            hwnd = self._ensure_hwnd(throttle_failure=True)
        except Exception:
            return False
        return int(self._user32.GetForegroundWindow()) == int(hwnd)

    def locate_client(self) -> dict:
        """返回抓图区域（客户区在屏幕上的绝对坐标 + 宽高）。"""
        hwnd = self._ensure_hwnd()
        if self._user32.IsIconic(hwnd):
            raise RuntimeError("游戏窗口被最小化了，请还原到屏幕上。")

        rect = wintypes.RECT()
        if not self._user32.GetClientRect(hwnd, ctypes.byref(rect)):
            raise RuntimeError("读取游戏窗口客户区尺寸失败（窗口可能刚刚关闭）。")
        origin = wintypes.POINT(0, 0)
        self._user32.ClientToScreen(hwnd, ctypes.byref(origin))
        width, height = int(rect.right - rect.left), int(rect.bottom - rect.top)

        expected = self.expected_client_size
        if (width, height) != expected:
            raise RuntimeError(
                f"游戏客户区尺寸是 {width}x{height}，但预期是 {expected[0]}x{expected[1]}。\n"
                f"  请把游戏窗口恢复到标定尺寸/缩放（不要最大化或拉伸）。"
            )
        return {"left": int(origin.x), "top": int(origin.y), "width": width, "height": height}

    def grab(self, require_foreground: bool = True) -> np.ndarray:
        """抓一帧完整客户区，返回 BGR 三通道 uint8 数组，形状 (height, width, 3)。"""
        region = self.locate_client()
        if require_foreground and not self.is_foreground():
            raise RuntimeError("游戏窗口不在最前面，桌面抓屏会被其他窗口挡住。")

        if self._dxcam is not None:
            # dxcam 用 (左, 上, 右, 下) 的屏幕绝对像素坐标；只取“上一次 grab 之后新出现”的画面
            dx_region = (region["left"], region["top"], region["left"] + region["width"], region["top"] + region["height"])
            frame = self._dxcam.grab(region=dx_region)
            deadline = time.perf_counter() + CAPTURE_FRAME_TIMEOUT_SEC
            while frame is None and time.perf_counter() < deadline:
                time.sleep(CAPTURE_POLL_SEC)
                frame = self._dxcam.grab(region=dx_region)
            if frame is None:
                if self._last_dx_frame is not None:
                    return self._last_dx_frame  # 画面长时间静止：沿用上一帧，避免死等
                raise RuntimeError("dxcam 在限定时间内没有拿到任何新画面。")
            self._last_dx_frame = frame
            return frame

        # mss 兜底：返回 BGRA，前三个通道正好是 OpenCV 要的 BGR；copy 成连续内存
        raw = self._sct.grab(region)
        return np.ascontiguousarray(np.asarray(raw)[:, :, :3])

    def close(self) -> None:
        if self._dxcam is not None:
            try:
                self._dxcam.release()
            except Exception:
                pass
            self._dxcam = None
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None
