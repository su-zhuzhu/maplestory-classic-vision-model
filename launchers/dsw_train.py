# -*- coding: utf-8 -*-
"""
阿里云 DSW 单文件训练脚本（v3）—— 解压 data.zip 中的 v3 数据集（已划分好 train/val）训练并导出 ONNX。
适配外网访问慢的环境（GitHub / PyPI 直连不稳定）。

用法：把本文件内容整段复制到 DSW 的 Notebook 单元格运行，或在项目根目录终端运行：
    python launchers/dsw_train.py
需要改路径/参数就改下面的“配置”区。

v3 数据流程：
  * 从 DATA_SRC（默认 DSW 数据盘上的 data.zip）解压到 datasets/v3_raw；
  * 在解压目录中自动查找包含 data.yaml、images/、labels/ 的 v3 数据集根目录
    （支持压缩包内是 data.yaml 直接在根目录，或带了 v3/、datasets/v3/ 等外层目录）；
  * 直接使用数据集里已经划分好的 images/{train,val}、labels/{train,val}，不再重新拆分；
  * 把 data.yaml 里的 path 改写为当前机器上数据集根目录的绝对路径。
  * 其余（阿里云 pip 镜像、预训练权重国内加速下载、提前装 onnx / onnxslim /
    onnxruntime、YOLO_OFFLINE=true、cv2 缺 libGL 时换 headless 版）与旧版一致。

默认路径：
    /mnt/data/maplestory-classic-vision-data/data.zip  原始数据压缩包（DSW 数据盘路径）
    datasets/v3_raw                                   data.zip 解压目录（每次运行会清空重解压）
    artifacts/v3/v3                                   训练输出（weights/best.pt）
    artifacts/v3/base.pt                              权重交付文件
    artifacts/v3/mc_vision_v3.onnx                    ONNX 交付文件
    weights/yolo26n.pt                                预训练权重缓存
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

try:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
except NameError:  # 直接粘贴到 Notebook 单元格运行时没有 __file__
    PROJECT_ROOT = Path.cwd()

# ==================== 配置（运行前按需修改） ====================
VERSION = "v3"                                             # 数据/产物版本号：决定 datasets/v3_raw、artifacts/v3、mc_vision_v3.onnx
DATA_SRC = Path("/mnt/data/maplestory-classic-vision-data/data.zip")  # 原始数据：data.zip 或已解压目录（DSW 数据盘路径）
DATASET_DIR = PROJECT_ROOT / "datasets" / f"{VERSION}_raw" # data.zip 解压目录（v3 数据集，含 images/ labels/ data.yaml）
PROJECT_DIR = PROJECT_ROOT / "artifacts" / VERSION         # 训练结果根目录（训练输出在 PROJECT_DIR/RUN_NAME）
OUT_DIR = PROJECT_ROOT / "artifacts" / VERSION             # 交付文件输出目录（base.pt / mc_vision_<VERSION>.onnx）
RUN_NAME = VERSION                                         # 实验名，区分不同批次的训练结果

MODEL_NAME = "yolo26n.pt"                                  # 预训练模型文件名（yolo26n，比 yolo26s 更轻量）
MODEL_PATH = None                                          # 预训练权重路径：None = 自动用 WEIGHTS_DIR/{MODEL_NAME}（没有则下载）；也可填本地 .pt 路径
WEIGHTS_DIR = PROJECT_ROOT / "weights"                     # 预训练权重缓存目录（下载的 yolo26n.pt 放这里）
WEIGHTS_URLS = [                                           # yolo26n.pt 下载地址：国内加速镜像优先，最后直连 GitHub
    f"https://ghfast.top/https://github.com/ultralytics/assets/releases/download/v8.4.0/{MODEL_NAME}",
    f"https://gh-proxy.com/https://github.com/ultralytics/assets/releases/download/v8.4.0/{MODEL_NAME}",
    f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{MODEL_NAME}",
]

EPOCHS = 100                            # 训练轮数
TRAIN_IMGSZ = 1152                      # 训练用长边 1152
EXPORT_IMGSZ = (608, 1152)              # (H, W) 导出固定宽屏 ONNX 给 DirectML 推理
EXPECTED_ONNX_SHAPE = (1, 3, *EXPORT_IMGSZ)  # 导出后校验固定输入 [1, 3, 608, 1152]
TRAIN_RECT = False                      # 是否启用 rect 训练（True = 按宽屏比例矩形拼 batch；False = 方形 resize+padding）
DEVICE = None                           # 训练设备：None = 自动选择；也可填 0（第一块 GPU）/ "0,1" / "cpu"
BATCH = None                            # 批大小：None = 由 ultralytics 自动选择

HSV_H = 0.0                             # 色相增强幅度：2D 游戏颜色固定，设为 0 不扰动色相
HSV_S = 0.1                             # 饱和度增强幅度：只做轻微饱和度扰动
CLOSE_MOSAIC = 20                       # 最后多少轮关闭 mosaic 增强，让模型适应真实单图分布
PATIENCE = 25                           # 早停耐心：连续多少轮验证集无提升就提前停止（ultralytics 默认 100，0 = 关闭早停）

PT_NAME = "base.pt"                     # 交付权重文件名（训练完成后复制到 OUT_DIR/PT_NAME）
ONNX_NAME = f"mc_vision_{VERSION}.onnx"    # 交付 ONNX 文件名（导出后复制到 OUT_DIR/ONNX_NAME）
ONNX_OPSET = 12                         # ONNX opset 版本（推理端兼容性通常用 12）

PIP_INDEX = "https://mirrors.aliyun.com/pypi/simple/"      # PyPI 镜像地址（DSW 直连官方源慢，默认阿里云）
SKIP_INSTALL = False                                       # True = 跳过依赖检查/安装（依赖已齐时可跳过）
# ================================================================

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
REQUIRED_MODULES = {
    "ultralytics": "ultralytics",
    "onnx": "onnx",
    "onnxslim": "onnxslim",
    "onnxruntime": "onnxruntime",
}


def install_missing() -> None:
    missing = [pkg for mod, pkg in REQUIRED_MODULES.items() if importlib.util.find_spec(mod) is None]
    if not missing:
        print("[dsw] 训练/导出依赖已齐全，跳过安装。", flush=True)
        return

    print(f"[dsw] 缺少依赖 {missing}，使用镜像安装：{PIP_INDEX}", flush=True)
    host = urllib.parse.urlparse(PIP_INDEX).netloc

    def pip_install(*pkgs: str) -> None:
        cmd = [sys.executable, "-m", "pip", "install", "-i", PIP_INDEX, "--trusted-host", host,
               "--timeout", "120", "--retries", "5", *pkgs]
        print("\n>>> " + " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)

    pip_install(*missing)

    # 无图形界面的 Linux 上 opencv-python 可能缺 libGL，失败时换 headless 版
    try:
        import cv2  # noqa: F401
    except Exception:
        print("[dsw] import cv2 失败，改装 opencv-python-headless ...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "opencv-python"], check=False)
        pip_install("opencv-python-headless")
    importlib.invalidate_caches()


def download_file(url: str, dest: Path, timeout: int = 30) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        print(f"[dsw] 尝试下载：{url}", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
        size_mb = tmp.stat().st_size / 1024 / 1024
        if size_mb < 1.0:
            raise RuntimeError(f"下载文件过小（{size_mb:.2f} MB），可能不是有效权重")
        tmp.replace(dest)
        print(f"[dsw] 下载成功：{dest}（{size_mb:.1f} MB）", flush=True)
        return True
    except Exception as exc:
        print(f"[dsw] 下载失败：{type(exc).__name__}: {exc}", flush=True)
        tmp.unlink(missing_ok=True)
        return False


def resolve_model() -> Path | str | None:
    if MODEL_PATH:
        model_path = Path(MODEL_PATH).expanduser()
        if model_path.is_file():
            return model_path.resolve()
        if model_path.suffix != ".pt":
            return str(MODEL_PATH)  # 例如 yolo26n.yaml，交给 ultralytics 处理
        print(f"[dsw] 指定的权重不存在：{model_path}", flush=True)
        target = model_path
    else:
        target = Path(WEIGHTS_DIR).expanduser().resolve() / MODEL_NAME
        for cand in (target, PROJECT_ROOT / "weights" / MODEL_NAME, PROJECT_ROOT / MODEL_NAME,
                     Path.cwd() / MODEL_NAME):
            if cand.is_file():
                print(f"[dsw] 使用本地权重：{cand}", flush=True)
                return cand.resolve()

    for i, url in enumerate(WEIGHTS_URLS):
        if download_file(url, target):
            return target
        if i + 1 < len(WEIGHTS_URLS):
            time.sleep(1)
    print(
        f"[启动失败] 无法下载 {MODEL_NAME}。\n"
        f"  请在有网环境下载后手动上传到：{target}\n"
        f"  下载地址：https://github.com/ultralytics/assets/releases/download/v8.4.0/{MODEL_NAME}\n"
        "  上传完成后重新运行本脚本（或把 MODEL_PATH 改成权重路径）。"
    )
    return None


def find_dataset_root(search_dir: Path) -> Path | None:
    """在解压目录中查找包含 data.yaml 且具备 images/、labels/ 的数据集根目录（优先层级最浅的）。"""
    candidates = sorted(
        (p.parent for p in search_dir.rglob("data.yaml")),
        key=lambda p: (len(p.relative_to(search_dir).parts), str(p)),
    )
    for root in candidates:
        if (root / "images").is_dir() and (root / "labels").is_dir():
            return root
    return None


def extract_dataset(src: Path, extract_dir: Path) -> Path:
    """将 data.zip 解压到 extract_dir（每次清空），返回数据集根目录；src 为目录时直接使用。"""
    if src.is_file():
        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)
        print(f"[数据] 解压 {src} -> {extract_dir}", flush=True)
        with zipfile.ZipFile(src, "r") as zf:
            zf.extractall(extract_dir)
        search_root = extract_dir
    elif src.is_dir():
        search_root = src
    else:
        raise RuntimeError(f"找不到原始数据：{src}")

    root = find_dataset_root(search_root)
    if root is None:
        raise RuntimeError(
            f"{search_root} 里没找到 v3 数据集（需要包含 data.yaml、images/、labels/ 的目录）。\n"
            "  请确认 data.zip 里是 datasets/v3 的内容（含 images/train、images/val、labels/train、labels/val、data.yaml）。"
        )
    return root


def prepare_dataset(dataset_dir: Path) -> Path:
    """校验已解压的 v3 数据集结构，并把 data.yaml 的 path 改写为当前绝对路径，返回 data.yaml 路径。"""
    yaml_path = dataset_dir / "data.yaml"
    if not yaml_path.is_file():
        raise RuntimeError(f"找不到数据集配置：{yaml_path}")

    for split in ("train", "val"):
        img_dir = dataset_dir / "images" / split
        lbl_dir = dataset_dir / "labels" / split
        if not img_dir.is_dir() or not lbl_dir.is_dir():
            raise RuntimeError(f"数据集缺少目录：{img_dir} 或 {lbl_dir}")
        img_count = sum(1 for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
        lbl_count = sum(1 for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt")
        print(f"[数据] {split}: 图片 {img_count} 张，标签 {lbl_count} 个", flush=True)
        if img_count == 0:
            raise RuntimeError(f"{img_dir} 里没有图片，请确认数据集已打包进 data.zip。")

    # data.yaml 里原来可能是 Windows 路径，这里只改写 path 行，其余（train/val/names）保持不变
    lines = yaml_path.read_text(encoding="utf-8-sig").splitlines()
    path_line = f"path: {dataset_dir.as_posix()}"
    new_lines: list[str] = []
    replaced = False
    for line in lines:
        if line.strip().startswith("path:"):
            if not replaced:
                new_lines.append(path_line)
                replaced = True
            continue
        new_lines.append(line)
    if not replaced:
        new_lines.insert(0, path_line)
    yaml_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    print(f"[数据] 已更新 {yaml_path} 的 path 为：{dataset_dir.as_posix()}", flush=True)
    return yaml_path


def train_model(data_yaml: Path, model: str, project: Path) -> Path:
    """YOLO 训练，返回 best.pt 路径。"""
    from ultralytics import YOLO

    print(f"[训练] data={data_yaml} model={model} epochs={EPOCHS} imgsz={TRAIN_IMGSZ} rect={TRAIN_RECT} "
          f"-> {project / RUN_NAME}", flush=True)
    yolo = YOLO(model)
    kwargs = dict(
        data=str(data_yaml),
        epochs=EPOCHS,
        imgsz=TRAIN_IMGSZ,
        rect=TRAIN_RECT,
        hsv_h=HSV_H,
        hsv_s=HSV_S,
        close_mosaic=CLOSE_MOSAIC,
        patience=PATIENCE,
        project=str(project),
        name=RUN_NAME,
        exist_ok=True,
    )
    if DEVICE is not None:
        kwargs["device"] = DEVICE
    if BATCH is not None:
        kwargs["batch"] = BATCH
    yolo.train(**kwargs)

    best_pt = project / RUN_NAME / "weights" / "best.pt"
    if not best_pt.is_file():
        raise RuntimeError(f"训练结束但没找到 {best_pt}，请检查训练日志。")
    print(f"[训练] 完成，最佳权重：{best_pt}", flush=True)
    return best_pt


def export_onnx(weights: Path, out_dir: Path) -> tuple[Path, Path]:
    """导出 ONNX，并把 best.pt / onnx 复制为交付文件名，返回 (pt 路径, onnx 路径)。"""
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[导出] 加载权重：{weights}", flush=True)
    onnx_path = YOLO(str(weights)).export(format="onnx", opset=ONNX_OPSET, imgsz=EXPORT_IMGSZ, dynamic=False)
    if not onnx_path or not Path(onnx_path).is_file():
        raise RuntimeError(f"导出失败：未生成 ONNX 文件（返回 {onnx_path!r}）")
    verify_onnx_input(onnx_path, EXPECTED_ONNX_SHAPE)

    pt_out = out_dir / PT_NAME
    onnx_out = out_dir / ONNX_NAME
    shutil.copy2(weights, pt_out)
    shutil.copy2(onnx_path, onnx_out)
    print(f"[导出] 权重：{pt_out}\n[导出] ONNX：{onnx_out}", flush=True)
    return pt_out, onnx_out


def verify_onnx_input(onnx_path: Path | str, expected: tuple[int, ...]) -> None:
    """校验 ONNX 输入为固定形状（如 [1, 3, 512, 960]），动态轴或不匹配直接报错。"""
    import onnx

    model = onnx.load(str(onnx_path))
    inputs = list(model.graph.input)
    if not inputs:
        raise RuntimeError(f"导出失败：{onnx_path} 没有输入节点")
    dims = []
    for d in inputs[0].type.tensor_type.shape.dim:
        if d.HasField("dim_value") and d.dim_value > 0:
            dims.append(int(d.dim_value))
        else:
            dims.append(d.dim_param or "?")
    if tuple(dims) != tuple(expected):
        raise RuntimeError(
            f"ONNX 输入形状不符合预期：实际 {dims}，期望 {list(expected)}（固定 [1, 3, H, W]）。"
        )
    print(f"[导出] ONNX 输入形状校验通过：{dims}", flush=True)


def main() -> int:
    src = Path(DATA_SRC).expanduser().resolve()
    if not src.exists():
        print(f"[启动失败] 找不到原始数据：{src}\n  请确认 data.zip 已上传到 DSW 数据盘，或修改脚本顶部的 DATA_SRC。")
        return 2

    print(f"[dsw] 脚本版本：{VERSION}（数据源 {src}，输出 {OUT_DIR}）", flush=True)

    # 避免 ultralytics 做联网检查/自动 pip 安装（外网慢）；ONNX 依赖在下面提前用镜像装好
    os.environ["YOLO_OFFLINE"] = "true"

    if not SKIP_INSTALL:
        try:
            install_missing()
        except subprocess.CalledProcessError as exc:
            print(f"[启动失败] 安装依赖失败：{exc}\n  可稍后重试，或修改顶部的 PIP_INDEX。")
            return 2

    model = resolve_model()
    if model is None:
        return 2
    print(f"[dsw] 预训练权重：{model}", flush=True)

    project_dir = Path(PROJECT_DIR).expanduser().resolve()
    out_dir = Path(OUT_DIR).expanduser().resolve()

    extract_dir = Path(DATASET_DIR).expanduser().resolve()
    try:
        dataset_dir = extract_dataset(src, extract_dir)
    except (RuntimeError, zipfile.BadZipFile) as exc:
        print(f"[启动失败] 解压/定位数据集失败：{exc}")
        return 2
    print(f"[dsw] 数据集根目录：{dataset_dir}", flush=True)

    data_yaml = prepare_dataset(dataset_dir)
    best_pt = train_model(data_yaml, str(model), project_dir)
    pt_out, onnx_out = export_onnx(best_pt, out_dir)
    print(
        f"\n[dsw] 全部完成，可在 JupyterLab 文件浏览器中下载：\n  {pt_out}\n  {onnx_out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    code = main()
    if "__file__" in globals():
        raise SystemExit(code)
