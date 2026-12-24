# Maplestory Classic Vision Model

[![Model License: AGPL-3.0](https://img.shields.io/badge/Model%20License-AGPL--3.0-blue?style=flat-square)](https://www.gnu.org/licenses/agpl-3.0.html)

[![Model on HF](https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg)](https://huggingface.co/zhuzhu-studio/maplestory-classic-vision-model)

设计理念受 Tesla FSD 纯视觉感知路线启发，仅通过游戏画面获取环境信息，利用计算机视觉模型识别画面中的怪物等关键游戏对象，并将识别结果转化为结构化场景信息，为后续自主决策与游戏操作提供视觉基础。

**画面采集 → 帧筛选 → 场景分 session → 数据标注 / 合成 → YOLO 训练 → ONNX 导出**。

模型基于 Ultralytics YOLO（v3 默认 `yolo26n.pt`，v3s 高精度版 `yolo26s.pt`）；当前 v3 数据集为单类别 `monster`，v1 / v2 已废弃。

## 目录结构

```
.
├── scripts/                    # 本地（Windows）数据采集与整理脚本
│   ├── capture.py              #   自动录制游戏画面（仅前台时录制，离开前台自动暂停）
│   ├── game_capture.py         #   游戏窗口抓屏核心：Win32 定位客户区 + dxcam/mss 抓屏
│   ├── pick_frames.py          #   按重复 / 分辨率 / 黑屏 / 异常画面规则筛选真实截图
│   ├── split_session.py        #   按左上角小地图地图名自动切分 session
│   ├── split_dataset.py        #   按 session 划分 train/val 并导出 YOLO 数据集
│   └── synth_dataset.py        #   基于透明怪物 / 道具 PNG 的 Cut-Paste 合成数据集生成
├── launchers/                  # 云端训练单文件脚本（整段复制到 Notebook 即可运行）
│   └── dsw_train.py            #   阿里云 DSW：训练并导出 ONNX
├── raw/                        # 原始素材与录制帧（不入库）
│   ├── monsters/               #   透明怪物站立图（135 张）
│   ├── items/                  #   透明道具图（5422 张，合成时作干扰物）
│   ├── towns/                  #   无怪物背景图（113 张）
│   └── v3/                     #   人工标注的真实游戏截图（按 session 组织）
├── datasets/                   # 整理后的 YOLO 数据集（不入库）
├── artifacts/                  # 训练输出与交付文件 base.pt / mc_vision_*.onnx（不入库）
├── weights/                    # 预训练权重缓存（不入库）
├── pyproject.toml              # 项目依赖（uv）
├── requirements.txt            # pip 依赖
└── uv.lock
```

## 环境要求

- Python **3.12+**
- 本地采集仅在 **Windows** 下可用（依赖 Win32 API、dxcam/mss）
- 推荐使用 [uv](https://docs.astral.sh/uv/) 管理环境：

```bash
uv sync
# 或
pip install -r requirements.txt
```

## 使用流程

### 1. 采集游戏画面

启动游戏（窗口客户区需为 `1366x768`，标题包含 `冒险岛怀旧服`），然后：

```bash
python scripts/capture.py
```

- 游戏在前台时按间隔截图保存到 `raw/`；切出游戏自动暂停、切回自动继续
- 默认裁剪客户区 `0 0 1366 700`（去掉底部 UI），时间戳命名 `frame_YYYYMMDD_HHMMSS_mmm.png`
- 终端 `Ctrl+C` 结束录制

### 2. 筛选与场景切分（真实截图）

```bash
# 过滤重复 / 黑屏 / 过曝 / 异常纯色 / 分辨率不符 / 损坏图片
python scripts/pick_frames.py raw/v3/train

# 按左上角小地图地图名把筛选后的截图切分为 session_N
python scripts/split_session.py raw/v3/train/good
```

`pick_frames.py` 规则：SHA256 精确去重；全局 pHash 汉明距离 ≤ 6 判为疑似重复（≤ 12 时再用平移对齐后的 3×3 分块 pHash 复筛，平均汉明距离 ≤ 15 判重）；期望分辨率 `1366x700`；灰度均值 < 15 或暗像素占比 > 90% 判为黑屏，均值 > 245 或亮像素占比 > 90% 判为过曝，标准差 < 5 或单一灰度占比 > 95% 判为异常纯色；结果输出到 `good` / `bad` / `review`，原图不移动。

`split_session.py` 规则：按文件名时间顺序裁剪左上角小地图标题区（x<170, y<74，屏蔽 y<24 按钮栏），用 RapidOCR 识别最下面一行文字作为地图名；相邻图片地图名相同归入同一 session，地图名变化即开始新 session；输出 `session_N` 从已有最大编号 + 1 开始。

### 3. 标注与数据集划分（真实截图）

真实截图使用标注工具完成标注，并转换为 YOLO 格式（图片 + 同名 `.txt`，`class cx cy w h` 归一化坐标，`classes.txt`）。随后划分数据集：

```bash
python scripts/split_dataset.py
# 默认 --src datasets/tmp_raw -> --out datasets/tmp，参数：
#   --train-ratio 0.85   --neg-ratio 0.05   --seed 42   --rounds 200
```

`split_dataset.py` 规则：

- 以 session 为最小不可拆分单位，固定随机种子打乱顺序，经多轮随机贪心 + 局部搜索（单 session 移动 / 跨集合交换）使 train / val 正样本数量接近 **85% : 15%**；
- 同时对齐 Bounding Box 实例总数及尺寸分布（按 `sqrt(面积)`：小 < 32px，中 32~96px，大 ≥ 96px），并限制 val 不被单个大 session 主导；
- 负样本（无同名 `.txt` 或 `.txt` 为空）从各集合所辖 session 的负样本池中随机抽取，**混入约 5%**（`--neg-ratio`），负样本写成空标签；
- 人工确认后复制为 `images/{train,val}`、`labels/{train,val}`、`data.yaml`、`classes.txt`、`split_manifest.json`。

### 4. Cut-Paste 合成数据

```bash
python scripts/synth_dataset.py \
  --monsters raw/monsters --bg raw/towns --distractors raw/items \
  --out datasets/v3_base --num 1800
```

`synth_dataset.py` 默认规则：在 640×640 画布上，每图粘贴 3–12 只怪物（怪物间最大 IoU 0.45），按 alpha ≥ 160 提取主体核心框（过滤光环等弱透明特效）；对每只怪物随机施加水平翻转、缩放 0.82–1.18、纵横比拉伸 0.88–1.12、仿射错切 ≤ 0.12、亮度/对比度抖动、受击闪白（0.22）、半透明淡出（0.20，最低不透明度 0.35）、伤害数字遮挡（0.35）与技能光效遮挡（0.25）；75% 的图片最多贴入 10 个道具干扰物（不打标签）；约 5% 为纯背景 + 道具的负样本（空标签）；`seed=42`，输出标准 YOLO 单类数据集。

### 5. 云端训练

把 `launchers/dsw_train.py` 整段复制到 DSW Notebook 单元格运行，或在项目根目录执行 `python launchers/dsw_train.py`。路径与超参数在文件顶部「配置」区修改（当前 `VERSION = "v3"`）。

DSW 默认路径：

```
/mnt/data/maplestory-classic-vision-data/data.zip  原始数据（已划分的 v3 数据集）
datasets/v3_raw                                    data.zip 解压目录
artifacts/v3/v3                                    训练输出（weights/best.pt）
artifacts/v3/base.pt                               交付权重（v3，yolo26n）
artifacts/v3/mc_vision_v3.onnx                     交付 ONNX（v3，opset 12，静态输入）
artifacts/v3/base_s.pt                             交付权重（v3s 高精度版，yolo26s）
artifacts/v3/mc_vision_v3s.onnx                    交付 ONNX（v3s，opset 12，静态输入）
weights/yolo26n.pt                                 预训练权重缓存（v3）
weights/yolo26s.pt                                 预训练权重缓存（v3s）
```

主要训练参数：`EPOCHS=100`，`TRAIN_IMGSZ=1152`（`TRAIN_RECT=False`），导出 `EXPORT_IMGSZ=(608, 1152)`、`dynamic=False`（固定 `[1, 3, 608, 1152]`，导出后自动校验），`HSV_H=0` / `HSV_S=0.1`（2D 游戏颜色固定，不做色相扰动），`CLOSE_MOSAIC=20`，`PATIENCE=25`。默认 `MODEL_NAME=yolo26n.pt` 得到 v3；切换为 `yolo26s.pt` 并用 `base_s.pt` / `mc_vision_v3s.onnx` 命名即得到 v3s。

## 模型指标

验证集为 v3 / v3s 同一划分的 198 张（1058 个实例）；推理速度为单帧 batch=1、ONNX Runtime 1.32.0 下 50 次模型前向均值（不含预处理 / 后处理 / NMS），CPU 为本机 Intel CPU 12 线程，DirectML 为 GPU。

| 指标                                  | v3 (yolo26n) | v3s (yolo26s) |
| ------------------------------------- | ------------ | ------------- |
| Precision                             | 0.960        | 0.956         |
| Recall                                | 0.942        | 0.956         |
| mAP@0.5                               | 0.974        | 0.980         |
| mAP@0.5:0.95                          | 0.712        | 0.728         |
| 推理速度 (ONNX Runtime, CPU)          | ~60 ms       | ~165 ms       |
| 推理速度 (ONNX Runtime, DirectML GPU) | ~10 ms       | ~29 ms        |

> v3 最佳权重为第 57 轮（早停于第 82 轮，日志 `artifacts/v3/evaluation.log`）；v3s 最佳权重为第 61 轮（早停于第 86 轮，日志 `artifacts/v3/evaluation_s.log`）。

## v3 数据集组成

v3 数据集由**人工标注的真实游戏截图**与 **Cut-Paste 合成图像**两部分组成，仅含 `monster` 一类：

- **真实游戏截图（约 1300 张，人工标注）**：由 `pick_frames.py` 完成去重、分辨率与黑屏/异常画面过滤；`split_session.py` 按小地图地图名自动切分为 session；`split_dataset.py` 以 session 为单位按 85% : 15% 划分 train / val，并混入约 5% 负样本。当前数据共 166 个 session、1252 张正样本（带怪物框）与 267 张负样本；输出 train 1120 张（正 1064 + 负 56）、val 198 张（正 188 + 负 10）。
- **Cut-Paste 合成数据（1800 张）**：基于 **135 张透明怪物站立图**、**5422 张透明道具图**、**113 张无怪物背景图**，按 `synth_dataset.py` 默认规则生成，全部补入训练集，用于覆盖全部怪物的基础外观识别。
- 最终训练集：2920 张（真实正样本 1064 + 真实负样本 56 + 合成 1800）；验证集：198 张（真实正样本 188 + 真实负样本 10）。

## 版本说明

- **v1（废弃）**：类别 `monster`、`rope`，交付文件 `artifacts/v1/base.pt`、`artifacts/v1/mc_vison.onnx`。
- **v2（废弃）**：类别 `monster`、`rope`，真实截图 8:2 随机划分（1314 张），输入 640 × 640，产物 `artifacts/v2`。
- **v3（当前）**：单类别 `monster`，真实截图（约 1300 张，经 `pick_frames.py` → `split_session.py` → `split_dataset.py` 处理）+ Cut-Paste 合成数据（1800 张）；模型 `yolo26n.pt`，训练输入 1152，导出固定输入 `[1, 3, 608, 1152]`，产物 `artifacts/v3`，ONNX 命名 `mc_vision_v3.onnx`；另提供基于 `yolo26s.pt` 的高精度版 **v3s**（`artifacts/v3/base_s.pt`、`artifacts/v3/mc_vision_v3s.onnx`，同数据、同训练配置与输入尺寸；mAP@0.5 0.980、mAP@0.5:0.95 0.728）。
  - **能力边界**：v3 覆盖全部怪物的合成基础识别，以及**金银岛**怪物在真实游戏场景中的强化识别；真实截图未覆盖金银岛以外的全部怪物地图，缺少全怪物的真实场景数据。
- **v4（计划）**：补充覆盖更多怪物与更多地图的真实游戏截图及标注，将真实场景识别扩展到更多怪物，降低对合成数据的依赖。
