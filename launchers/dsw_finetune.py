# -*- coding: utf-8 -*-
"""
阿里云 DSW 单文件微调脚本 —— 以已经训练好的 base.pt 为底模，用新数据继续微调 YOLO，
并导出 ONNX。整体参考 dsw_train.py，适配外网访问慢的环境（GitHub / PyPI 直连不稳定）。

用法：把本文件内容整段复制到 DSW 的 Notebook 单元格运行，或在项目根目录终端运行：
    python launchers/dsw_finetune.py
需要改路径/参数就改下面的“配置”区。

与 dsw_train.py 的区别：
  * 不下载任何预训练权重，直接把 BASE_MODEL（默认 artifacts/v1/base.pt）作为底模；
  * 默认用 v2 新数据（新增 ledge_edge 类别），数据集/输出都放在 v2 目录，不覆盖 v1；
  * 其余（阿里云 pip 镜像、提前装 onnx / onnxslim / onnxruntime、YOLO_OFFLINE=true、
    cv2 缺 libGL 时换 headless 版）与 dsw_train.py 一致。

默认路径：
    artifacts/v1/base.pt        底模权重（微调起点，必须存在）
    /mnt/data/maplestory-classic-vision-data/data.zip   新数据（微调数据，按需改成实际文件名）
    datasets/v2/yolo            整理后的 YOLO 数据集（原始解压到 datasets/v2/yolo_raw）
    artifacts/v2/v02            微调训练输出（weights/best.pt）
    artifacts/v2/base.pt        微调后的权重交付文件
    artifacts/v2/mc_vison.onnx  微调后导出的 ONNX 交付文件
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import random
import shutil
import subprocess
import sys
import urllib.parse
import zipfile
from pathlib import Path

try:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
except NameError:  # 直接粘贴到 Notebook 单元格运行时没有 __file__
    PROJECT_ROOT = Path.cwd()

# ==================== 配置（运行前按需修改） ====================
BASE_MODEL = Path("/mnt/data/maplestory-classic-vision-data/base.pt")   # 底模权重（微调起点，必须存在）
DATA_SRC = Path("/mnt/data/maplestory-classic-vision-data/data.zip")  # 微调数据：data.zip 或已解压目录（DSW 数据盘路径，按实际文件名修改）
DATASET_DIR = PROJECT_ROOT / "datasets" / "v2" / "yolo"    # 整理后的 YOLO 数据集输出目录（images/ labels/ data.yaml）
PROJECT_DIR = PROJECT_ROOT / "artifacts" / "v2"            # 训练结果根目录（训练输出在 PROJECT_DIR/RUN_NAME）
OUT_DIR = PROJECT_ROOT / "artifacts" / "v2"                # 交付文件输出目录（base.pt / mc_vison.onnx）
RUN_NAME = "v02"                                           # 实验名，区分不同批次的训练结果

EPOCHS = 100                           # 微调训练轮数（按需调整；底模已收敛，通常可比从头训练少）
IMGSZ = 640                            # 输入图片尺寸（长边缩放到该值，需与底模训练时一致）
DEVICE = None                          # 训练设备：None = 自动选择；也可填 0（第一块 GPU）/ "0,1" / "cpu"
BATCH = None                           # 批大小：None = 由 ultralytics 自动选择

VAL_RATIO = 0.2                        # 验证集比例（0.2 = 8:2 拆分 train / val）
SEED = 42                              # 随机种子（保证每次拆分结果一致）
HSV_H = 0.0                            # 色相增强幅度：2D 游戏颜色固定，设为 0 不扰动色相
HSV_S = 0.1                            # 饱和度增强幅度：只做轻微饱和度扰动
CLOSE_MOSAIC = 20                      # 最后多少轮关闭 mosaic 增强，让模型适应真实单图分布
PATIENCE = 25                          # 早停耐心：连续多少轮验证集无提升就提前停止（ultralytics 默认 100，0 = 关闭早停）

PT_NAME = "base.pt"                    # 交付权重文件名（微调完成后复制到 OUT_DIR/PT_NAME）
ONNX_NAME = "mc_vison.onnx"            # 交付 ONNX 文件名（导出后复制到 OUT_DIR/ONNX_NAME）
ONNX_OPSET = 12                        # ONNX opset 版本（推理端兼容性通常用 12）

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
        print("[dsw-ft] 训练/导出依赖已齐全，跳过安装。", flush=True)
        return

    print(f"[dsw-ft] 缺少依赖 {missing}，使用镜像安装：{PIP_INDEX}", flush=True)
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
        print("[dsw-ft] import cv2 失败，改装 opencv-python-headless ...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "opencv-python"], check=False)
        pip_install("opencv-python-headless")
    importlib.invalidate_caches()


def read_class_names(raw_dir: Path) -> list[str]:
    for path in sorted(raw_dir.rglob("*")):
        if path.is_file() and path.name.lower() == "classes.txt":
            names = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
            if names:
                print(f"[数据] 从 {path} 读取类别：{names}", flush=True)
                return names
    print("[数据] 未找到 classes.txt，类别使用默认值 ['monster']", flush=True)
    return ["monster"]


def check_label_classes(txt_files: list[Path], names: list[str]) -> None:
    max_id = -1
    for txt in txt_files:
        for line in txt.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            parts = line.split()
            if not parts:
                continue
            try:
                cls_id = int(float(parts[0]))
            except ValueError:
                print(f"[数据] 警告：{txt} 有非数字类别行：{line!r}", flush=True)
                continue
            max_id = max(max_id, cls_id)
    if max_id >= len(names):
        raise RuntimeError(
            f"标签里出现类别 id {max_id}，但当前只配置了 {len(names)} 个类别 {names}。请检查 classes.txt。"
        )


def prepare_dataset(src: Path, out_dir: Path) -> Path:
    """解压（如果是 zip）-> 收集图片和同名 txt 标签 -> 8:2 拆分 -> 生成 data.yaml，返回 data.yaml 路径。"""
    if not (0.0 < VAL_RATIO < 1.0):
        raise ValueError("VAL_RATIO 必须在 0 和 1 之间")

    if src.is_file():
        raw_dir = out_dir.parent / f"{out_dir.name}_raw"
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)
        print(f"[数据] 解压 {src} -> {raw_dir}", flush=True)
        with zipfile.ZipFile(src, "r") as zf:
            zf.extractall(raw_dir)
    else:
        raw_dir = src

    images = sorted(p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)
    txt_files = [p for p in raw_dir.rglob("*.txt") if p.is_file() and p.name.lower() != "classes.txt"]
    txt_map = {p.stem: p for p in txt_files}
    print(f"[数据] 找到图片 {len(images)} 张，标签 {len(txt_map)} 个", flush=True)
    if not images:
        raise RuntimeError(f"{raw_dir} 里没找到图片，请确认数据源内容正确。")

    names = read_class_names(raw_dir)
    check_label_classes(txt_files, names)

    rng = random.Random(SEED)
    rng.shuffle(images)
    val_count = max(1, int(len(images) * VAL_RATIO))
    if len(images) > 1:
        val_count = min(val_count, len(images) - 1)
    splits = {"val": images[:val_count], "train": images[val_count:]}

    for sub in ("images", "labels"):
        target = out_dir / sub
        if target.exists():
            shutil.rmtree(target)
    for split, items in splits.items():
        img_dir = out_dir / "images" / split
        lbl_dir = out_dir / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        for img_path in items:
            shutil.copy2(img_path, img_dir / img_path.name)
            lbl_path = txt_map.get(img_path.stem)
            if lbl_path is not None:
                shutil.copy2(lbl_path, lbl_dir / f"{img_path.stem}.txt")
        print(f"[数据] {split}: {len(items)} 张", flush=True)

    names_repr = "[" + ", ".join(repr(str(n)) for n in names) + "]"
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(
        f"path: {out_dir.as_posix()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {len(names)}\n"
        f"names: {names_repr}\n",
        encoding="utf-8",
    )
    print(f"[数据] 已生成 {yaml_path}（nc={len(names)}, names={names}）", flush=True)
    return yaml_path


def train_model(data_yaml: Path, base_model: Path, project: Path) -> Path:
    """以 base_model 为底模微调，返回 best.pt 路径。"""
    from ultralytics import YOLO

    print(f"[微调] data={data_yaml} base={base_model} epochs={EPOCHS} imgsz={IMGSZ} -> {project / RUN_NAME}",
          flush=True)
    yolo = YOLO(str(base_model))
    kwargs = dict(
        data=str(data_yaml),
        epochs=EPOCHS,
        imgsz=IMGSZ,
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
    print(f"[微调] 完成，最佳权重：{best_pt}", flush=True)
    return best_pt


def export_onnx(weights: Path, out_dir: Path) -> tuple[Path, Path]:
    """导出 ONNX，并把 best.pt / onnx 复制为交付文件名，返回 (pt 路径, onnx 路径)。"""
    from ultralytics import YOLO

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[导出] 加载权重：{weights}", flush=True)
    onnx_path = YOLO(str(weights)).export(format="onnx", opset=ONNX_OPSET, imgsz=IMGSZ)
    if not onnx_path or not Path(onnx_path).is_file():
        raise RuntimeError(f"导出失败：未生成 ONNX 文件（返回 {onnx_path!r}）")

    pt_out = out_dir / PT_NAME
    onnx_out = out_dir / ONNX_NAME
    shutil.copy2(weights, pt_out)
    shutil.copy2(onnx_path, onnx_out)
    print(f"[导出] 权重：{pt_out}\n[导出] ONNX：{onnx_out}", flush=True)
    return pt_out, onnx_out


def main() -> int:
    base_model = Path(BASE_MODEL).expanduser().resolve()
    if not base_model.is_file():
        print(f"[启动失败] 找不到底模权重：{base_model}")
        print("  请确认已经训练出 base.pt（或修改脚本顶部的 BASE_MODEL）。")
        return 2

    src = Path(DATA_SRC).expanduser().resolve()
    if not src.exists():
        print(f"[启动失败] 找不到微调数据：{src}")
        return 2

    # 避免 ultralytics 做联网检查/自动 pip 安装（外网慢）；ONNX 依赖在下面提前用镜像装好
    os.environ["YOLO_OFFLINE"] = "true"

    if not SKIP_INSTALL:
        try:
            install_missing()
        except subprocess.CalledProcessError as exc:
            print(f"[启动失败] 安装依赖失败：{exc}\n  可稍后重试，或修改顶部的 PIP_INDEX。")
            return 2

    print(f"[dsw-ft] 底模权重：{base_model}", flush=True)

    dataset_dir = Path(DATASET_DIR).expanduser().resolve()
    project_dir = Path(PROJECT_DIR).expanduser().resolve()
    out_dir = Path(OUT_DIR).expanduser().resolve()

    data_yaml = prepare_dataset(src, dataset_dir)
    best_pt = train_model(data_yaml, base_model, project_dir)
    pt_out, onnx_out = export_onnx(best_pt, out_dir)
    print(
        f"\n[dsw-ft] 全部完成，可在 JupyterLab 文件浏览器中下载：\n  {pt_out}\n  {onnx_out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    code = main()
    if "__file__" in globals():
        raise SystemExit(code)
