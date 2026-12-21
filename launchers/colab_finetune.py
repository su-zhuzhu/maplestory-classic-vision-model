# -*- coding: utf-8 -*-
"""
Google Colab 单文件微调脚本 —— 以已经训练好的 base.pt 为底模，用新数据继续微调 YOLO，
并导出 ONNX、自动下载交付文件。整体参考 colab_train.py。

用法：把本文件内容整段复制到 Colab 单元格里直接运行（需要改路径/参数就改下面的“配置”区）。

与 colab_train.py 的区别：
  * 不下载预训练权重，直接把 BASE_MODEL（默认 /content/base.pt）作为底模（需先上传）；
  * 默认用 v2 新数据（新增 ledge_edge 类别），工作目录单独放在 /content/v2，不覆盖上传的 v1 base.pt；
  * 其余（安装 ultralytics、整理数据、训练参数、导出 ONNX、自动下载）与 colab_train.py 一致。

默认约定：
    /content/base.pt            底模权重（v1 训练得到的 base.pt，请先上传）
    /content/data.zip           微调用的新数据（v2，请先上传）
    /content/v2/dataset         整理后的 YOLO 数据集（原始解压到 /content/v2/dataset_raw）
    /content/v2/runs/v02        微调训练输出
    /content/v2/base.pt         微调后的权重
    /content/v2/mc_vison.onnx   导出的 ONNX
结束时自动调用 google.colab.files 下载 base.pt 和 mc_vison.onnx。
"""

from __future__ import annotations

import importlib
import importlib.util
import random
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

# ==================== 配置（运行前按需修改） ====================
BASE_MODEL = Path("/content/base.pt")  # 底模权重（微调起点，必须存在；Colab 上请先上传 v1 训练出的 base.pt）
DATA_SRC = Path("/content/data.zip")   # 微调数据：data.zip 或已解压目录（Colab 默认需上传到 /content/data.zip）
WORK_DIR = Path("/content/v2")         # 工作目录：dataset / runs / 交付文件都放这里（与 v1 分开，避免覆盖底模）
RUN_NAME = "v02"                       # 实验名，训练输出在 WORK_DIR/runs/RUN_NAME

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

PT_NAME = "base.pt"                    # 交付权重文件名（微调完成后复制到 WORK_DIR/PT_NAME）
ONNX_NAME = "mc_vison.onnx"            # 交付 ONNX 文件名（导出后复制到 WORK_DIR/ONNX_NAME）
ONNX_OPSET = 12                        # ONNX opset 版本（推理端兼容性通常用 12）

SKIP_INSTALL = False                   # True = 不检查/安装 ultralytics（已装好可跳过以省时间）
AUTO_DOWNLOAD = True                   # True = 完成后调用 Colab 自动下载 base.pt 和 mc_vison.onnx
# ================================================================

try:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
except NameError:  # 直接粘贴到 Colab 单元格运行时没有 __file__
    PROJECT_ROOT = Path.cwd()

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_ultralytics() -> None:
    if importlib.util.find_spec("ultralytics") is None:
        print("[colab-ft] 未检测到 ultralytics，开始安装...", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)
    else:
        print("[colab-ft] ultralytics 已安装，跳过安装。", flush=True)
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
    base_model = BASE_MODEL.expanduser().resolve()
    if not base_model.is_file():
        print(f"[启动失败] 找不到底模权重：{base_model}")
        print("  请先把 v1 训练得到的 base.pt 上传到 Colab 的 /content 目录，或修改脚本顶部的 BASE_MODEL。")
        return 2

    src = DATA_SRC.expanduser().resolve()
    if not src.exists():
        print(f"[启动失败] 找不到微调数据：{src}")
        print("  请先把新数据的 data.zip 上传到 Colab 的 /content 目录，或修改脚本顶部的 DATA_SRC。")
        return 2

    work_dir = WORK_DIR.expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    if not SKIP_INSTALL:
        try:
            ensure_ultralytics()
        except subprocess.CalledProcessError as exc:
            print(f"[启动失败] 安装 ultralytics 失败：{exc}")
            return 2

    data_yaml = prepare_dataset(src, work_dir / "dataset")
    best_pt = train_model(data_yaml, base_model, work_dir / "runs")
    pt_out, onnx_out = export_onnx(best_pt, work_dir)
    print(f"\n[colab-ft] 全部完成：\n  {pt_out}\n  {onnx_out}", flush=True)

    if AUTO_DOWNLOAD:
        try:
            from google.colab import files  # type: ignore
            print(f"[colab-ft] 开始下载 {PT_NAME} 和 {ONNX_NAME} ...", flush=True)
            files.download(str(pt_out))
            files.download(str(onnx_out))
        except ImportError:
            print("[colab-ft] 当前不是 Colab 环境，跳过 files.download。", flush=True)
    return 0


if __name__ == "__main__":
    code = main()
    if "__file__" in globals():
        raise SystemExit(code)
