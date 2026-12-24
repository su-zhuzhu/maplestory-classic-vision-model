---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: object-detection
tags:
  - maplestory
  - object-detection
  - yolo
  - yolo26
---

# MapleStory Classic Vision Model

[![GitHub](https://img.shields.io/badge/GitHub-Repository-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/su-zhuzhu/maplestory-classic-vision-model)
![mAP50](https://img.shields.io/badge/mAP50-98%25-blue?style=flat-square)
![mAP50-95](https://img.shields.io/badge/mAP50--95-72.8%25-green?style=flat-square)
![Precision](https://img.shields.io/badge/Precision-95.6%25-orange?style=flat-square)
![Recall](https://img.shields.io/badge/Recall-95.6%25-purple?style=flat-square)

冒险岛怀旧服（2D 横版卷轴）游戏画面目标检测模型，用于识别场景中的 **怪物（monster）**，为后续自动决策 / 脚本操作提供结构化视觉信息。

> 本文件是面向 Hugging Face 模型主页 / 发布页的 Model Card 草稿。v3 模型规格与训练配置取自 `launchers/dsw_train.py` 当前设置；历史版本 v1 / v2 规格从 `artifacts/` 下的实际权重与 ONNX 文件核对得出；评估指标取自交付权重的最佳轮次验证结果。

## 模型信息

| 项目     | 内容                                                                                   |
| -------- | -------------------------------------------------------------------------------------- |
| 任务类型 | Object Detection（目标检测）                                                           |
| 基础架构 | Ultralytics YOLO26n / YOLO26s（`yolo26n.pt` 为 v3 默认，`yolo26s.pt` 为 v3s 高精度版） |
| 训练框架 | Ultralytics 8.4.249（`ultralytics>=8.4`）                                              |
| 输入尺寸 | 608 × 1152（v3，H×W 固定静态输入；训练输入 1152）                                      |
| 类别数量 | v3：1 类 `0 = monster`；v1 / v2：2 类 `0 = monster`、`1 = rope`                        |
| 模型格式 | PyTorch（`base.pt`）、ONNX（opset 12，simplify=True，静态 batch=1）                    |
| 推理框架 | Ultralytics / ONNX Runtime                                                             |
| 默认阈值 | Confidence = 0.25，NMS IoU = 0.45                                                      |
| 适用场景 | 冒险岛怀旧服游戏画面中的怪物检测（v1 / v2 另含绳索检测）                               |

### 版本与文件

| 版本       | 输入尺寸   | 类别          | ONNX 输出形状   | 文件                                                        |
| ---------- | ---------- | ------------- | --------------- | ----------------------------------------------------------- |
| v1（废弃） | 960 × 960  | monster, rope | `[1, 6, 18900]` | `artifacts/v1/base.pt`、`artifacts/v1/mc_vison.onnx`        |
| v2（废弃） | 640 × 640  | monster, rope | `[1, 6, 8400]`  | `artifacts/v2/base.pt`、`artifacts/v2/mc_vision_v2.onnx`    |
| v3         | 608 × 1152 | monster       | `[1, 5, 14364]` | `artifacts/v3/base.pt`、`artifacts/v3/mc_vision_v3.onnx`    |
| v3s        | 608 × 1152 | monster       | `[1, 5, 14364]` | `artifacts/v3/base_s.pt`、`artifacts/v3/mc_vision_v3s.onnx` |

> v3 与 v3s 使用同一 v3 数据集与训练配置，仅预训练权重不同：v3 基于 `yolo26n.pt`（轻量），v3s 基于 `yolo26s.pt`（精度更高）。

> v3 输入为宽屏固定尺寸 `[1, 3, 608, 1152]`（H×W），anchor 数为 76×144 + 38×72 + 19×36 = 14364。

## 训练数据

### v3 数据集

v3 为单类别（`monster`）数据集，由**人工标注的真实游戏截图**与 **Cut-Paste 合成图像**两部分组成。

#### 1. 真实游戏截图（约 1300 张，人工标注）

- 数据来源：冒险岛怀旧服（`1366x768` 客户区，裁剪为 `1366x700`）游戏截图，通过自研抓屏脚本采集。
- **帧筛选（`pick_frames.py`）**：精确重复（SHA256 相同）仅保留首张；全局 pHash 汉明距离 ≤ 6 判为疑似重复（≤ 12 时经平移对齐后做 3×3 分块 pHash 复筛，分块平均汉明距离 ≤ 15 判重）；分辨率须为默认 `1366x700`；灰度均值 < 15 或暗像素占比 > 90% 判为黑屏，均值 > 245 或亮像素占比 > 90% 判为过曝，标准差 < 5 或单一灰度占比 > 95% 判为近乎纯色异常；无法解码判为损坏。正常图片保留在 `good`，问题图片进入 `bad` / `review`，原文件不移动。
- **场景切分（`split_session.py`）**：按文件名时间顺序裁剪左上角小地图标题区（x<170, y<74，屏蔽 y<24 按钮栏），用 RapidOCR 识别最下面一行文字作为地图名称；相邻图片地图名相同则归入同一 session，地图名变化即开始新 session，输出 `session_N` 从已有最大编号 + 1 起，保证同一场景帧不跨集合。
- **数据集划分（`split_dataset.py`）**：以 session 为最小不可拆分单位，固定随机种子打乱顺序，通过多轮随机贪心 + 局部搜索（单 session 移动 / 跨集合交换）使 train / val 正样本量接近 **85% : 15%**，同时对齐 Bounding Box 实例总数及尺寸分布（按 `sqrt(面积)`：小 < 32px，中 32~96px，大 ≥ 96px），并惩罚 val 被单个大 session 主导；负样本（无同名 `.txt` 或 `.txt` 为空）从各集合所辖 session 的负样本池中随机抽取，按约 **5%**（`--neg-ratio 0.05`）混入每个集合，多余负样本不复制。
- 当前统计：166 个 session，1252 张正样本、267 张负样本；划分输出 train 1120 张（正 1064 + 负 56，负样本占比 5.00%）、val 198 张（正 188 + 负 10，负样本占比 5.05%）。

#### 2. Cut-Paste 合成数据（1800 张）

- 素材：**135 张**透明怪物站立图（`raw/monsters`）、**5422 张**透明道具图（`raw/items`，仅作干扰物，不打标签）、**113 张**无怪物背景图（`raw/towns`）。
- 生成规则（`synth_dataset.py` 默认参数）：640×640 画布，每图粘贴 3–12 只怪物、怪物间最大 IoU 0.45；按主体透明度 alpha ≥ 160 提取核心框以过滤光环等弱透明特效；对每只怪物随机施加水平翻转、缩放 0.82–1.18、纵横比拉伸 0.88–1.12、仿射错切 ≤ 0.12、亮度/对比度抖动、受击闪白（概率 0.22）、半透明淡出（概率 0.20，最低不透明度 0.35）、伤害数字遮挡（概率 0.35）与技能光效遮挡（概率 0.25）；75% 的图片最多贴入 10 个道具干扰物；约 5% 为纯背景 + 道具的负样本（0 只怪、空标签）；随机种子 42。
- 本版本实际生成 **1800 张**，全部补入训练集（不进入验证集），用于提升全部怪物外观的基础识别能力。
- 最终训练集：2920 张（真实正样本 1064 + 真实负样本 56 + 合成 1800）；验证集：198 张（真实正样本 188 + 真实负样本 10）。

#### 3. 历史版本（v2）

- 数据集规模：**1314 张**画面帧，共 **14230** 个标注框 —— `monster` 8157 个、`rope` 6073 个。
- 划分方式：随机 8:2 拆分（`seed=42`）—— 训练集 1052 张，验证集 262 张。

标注格式：YOLO `class_id cx cy w h`（归一化坐标）。原始截图、素材与标注文件**不随模型分发**（涉及游戏素材版权，见文末许可说明）。

### 能力范围与 v4 计划

- **v3**：通过 Cut-Paste 合成数据覆盖**全部怪物**的基础识别（静态站立外观、缩放 / 翻转 / 变形 / 遮挡等扰动），并通过人工标注的真实游戏截图强化**金银岛**区域怪物在真实场景中的识别。由于真实截图仅覆盖金银岛相关地图，缺少其余地图、全部怪物在真实游戏画面中的样本，v3 对非金银岛怪物的真实场景泛化能力有限。
- **v4（计划）**：补充覆盖更多怪物与更多地图的真实游戏截图及标注，将真实场景识别能力扩展到更多怪物，降低对合成数据的依赖。

## 训练配置

以下为 v3 配置（`launchers/dsw_train.py`）：

| 参数       | 值                                                                                         |
| ---------- | ------------------------------------------------------------------------------------------ |
| Epochs     | 100                                                                                        |
| 训练尺寸   | `TRAIN_IMGSZ=1152`（`TRAIN_RECT=False`，Ultralytics 默认方形 letterbox）                   |
| 导出尺寸   | `EXPORT_IMGSZ=(608, 1152)`（H×W，固定静态输入）                                            |
| Batch      | 自动选择                                                                                   |
| 预训练权重 | `yolo26n.pt`（v3，GitHub `ultralytics/assets` v8.4.0）；`yolo26s.pt`（v3s 高精度版）       |
| HSV 增强   | `hsv_h=0.0`（2D 游戏颜色固定，不做色相扰动），`hsv_s=0.1`                                  |
| Mosaic     | 最后 20 轮关闭（`close_mosaic=20`）                                                        |
| 早停       | `patience=25`（v3 实际于第 82 轮早停，最佳第 57 轮；v3s 实际于第 86 轮早停，最佳第 61 轮） |
| 导出       | ONNX opset 12，`dynamic=False`，导出后校验输入形状 `[1, 3, 608, 1152]`                     |

## 评估指标

> 验证集由 Ultralytics 训练流程自动评估：v1 / v2 为 8:2 随机拆分中的 20%（v2 为 262 张）；v3 / v3s 为同一验证集 **198 张**（1058 个实例，含 10 张背景负样本，训练集 2920 张，`imgsz=1152`），分别取最佳轮次 `best.pt` 的验证结果：v3 为 epoch 57（`yolo26n`，早停于第 82 轮，日志 `artifacts/v3/evaluation.log`），v3s 为 epoch 61（`yolo26s`，早停于第 86 轮，日志 `artifacts/v3/evaluation_s.log`）。
> 推理速度为单帧 batch=1、ONNX Runtime 1.32.0 下 50 次推理的均值，仅含模型前向，不含预处理 / 后处理 / NMS（v3 实测 `mc_vision_v3.onnx`，v3s 实测 `mc_vision_v3s.onnx`，输入均为 `[1, 3, 608, 1152]`）。CPU 为 `CPUExecutionProvider`、本机 Intel CPU（12 逻辑线程）；DirectML 为 `DmlExecutionProvider`（GPU，预热 10 次后测 50 次，含主机-设备同步）。

| 指标                                  | v1 (960) | v2 (640) | v3 (yolo26n) | v3s (yolo26s) |
| ------------------------------------- | -------- | -------- | ------------ | ------------- |
| Precision                             | 0.979    | 0.971    | 0.960        | 0.956         |
| Recall                                | 0.980    | 0.970    | 0.942        | 0.956         |
| mAP@0.5                               | 0.988    | 0.985    | 0.974        | 0.980         |
| mAP@0.5:0.95                          | 0.829    | 0.827    | 0.712        | 0.728         |
| 推理速度 (ONNX Runtime, CPU)          | ~152 ms  | ~58 ms   | ~60 ms       | ~165 ms       |
| 推理速度 (ONNX Runtime, DirectML GPU) | ~28 ms   | ~14 ms   | ~10 ms       | ~29 ms        |

## ONNX 推理说明

以下说明对应 v3 交付文件 `mc_vision_v3.onnx`（输入 `[1, 3, 608, 1152]`，输出 `[1, 5, 14364]`，单类别 `monster`）。v1 / v2 为历史版本（输入 960×960 / 640×640，输出 `[1, 6, 18900]` / `[1, 6, 8400]`，含 `monster`、`rope` 两类），不再推荐使用。

### 预处理

| 步骤             | 说明                                                                                                                                               |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| 颜色通道         | **RGB**（OpenCV 读入默认是 BGR，必须先 `cvtColor(BGR2RGB)`）                                                                                       |
| 缩放 / Letterbox | **需要 Letterbox**：等比缩放到 608 × 1152（H × W）以内，空白处居中填充，填充值 `(114, 114, 114)`；608 与 1152 均为 32 的倍数，无需额外 stride 对齐 |
| 归一化           | 仅 `pixel / 255.0` 缩放到 `[0, 1]`，**无** mean/std 归一化                                                                                         |
| 类型 / 布局      | `float32`，NCHW，形状固定为 `[1, 3, 608, 1152]`（batch=1，非动态）                                                                                 |
| 输入名           | `images`                                                                                                                                           |

### 输出 Tensor 结构

- 输出名 `output0`，形状 **`[1, 5, 14364]`**，即 `[batch, 4 + num_classes, num_anchors]`（14364 = 76×144 + 38×72 + 19×36，对应 stride 8/16/32 在 608×1152 输入上的网格）。
- 5 行的含义：
  - `row 0..3`：`cx, cy, w, h`，单位是 **608 × 1152 输入图中的像素坐标**（不是归一化值，也不是原图坐标）。
  - `row 4`：`monster` 置信度（已过 sigmoid，范围 0–1）。
- **没有单独的 objectness 列**，也没有坐标解码用的 DFL 分支，直接取用即可。
- **NMS 不包含在模型中**（导出时 `nms` 未启用、`end2end=False`、`dynamic=False`），所有 14364 个 anchor 的原始预测都会输出，需要在推理端自行做阈值过滤 + NMS。

### 后处理

1. 按 `conf > 0.25` 过滤候选框（单类别，`row 4` 即 `monster` 置信度）。
2. 对该类别做 NMS，IoU 阈值 `0.45`。
3. 将框从 608 × 1152 Letterbox 坐标系映射回原图：
   `x_orig = (x_lb - pad_left) / scale`，`y_orig = (y_lb - pad_top) / scale`，其中 `scale = min(608/h, 1152/w)`。

### 最小可运行示例（ONNX Runtime + OpenCV）

```python
import cv2
import numpy as np
import onnxruntime as ort

CLASSES = ["monster"]
CONF_THRES = 0.25
IOU_THRES = 0.45
IMG_H, IMG_W = 608, 1152          # 与 EXPORT_IMGSZ=(608, 1152) 一致

def letterbox(im, new_shape=(IMG_H, IMG_W), color=(114, 114, 114)):
    h, w = im.shape[:2]
    r = min(new_shape[0] / h, new_shape[1] / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (new_shape[1] - nw) / 2, (new_shape[0] - nh) / 2
    im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    im = cv2.copyMakeBorder(im, top, bottom, left, right,
                            cv2.BORDER_CONSTANT, value=color)
    return im, r, (left, top)

def preprocess(bgr):
    lb, r, (left, top) = letterbox(bgr)
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))[None]  # 1,3,608,1152
    return x, r, left, top

def postprocess(out, r, left, top):
    pred = out[0]                      # [5, 14364]
    cx, cy, bw, bh = pred[:4]          # 608x1152 letterbox 像素坐标
    confs = pred[4]                    # monster 置信度 [14364]

    keep = confs > CONF_THRES
    cx, cy, bw, bh = cx[keep], cy[keep], bw[keep], bh[keep]
    confs = confs[keep]

    # xywh -> xyxy，并映射回原图
    x1 = (cx - bw / 2 - left) / r
    y1 = (cy - bh / 2 - top) / r
    x2 = (cx + bw / 2 - left) / r
    y2 = (cy + bh / 2 - top) / r

    boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
    idx = cv2.dnn.NMSBoxes(boxes.tolist(), confs.tolist(),
                           CONF_THRES, IOU_THRES)
    return [
        {
            "class": CLASSES[0],
            "confidence": float(confs[i]),
            "bbox": [float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])],
        }
        for i in np.array(idx).reshape(-1)
    ]

if __name__ == "__main__":
    session = ort.InferenceSession("mc_vision_v3.onnx",
                                   providers=["CPUExecutionProvider"])
    img = cv2.imread("frame.png")          # 原图，如 1366x700
    x, r, left, top = preprocess(img)
    out = session.run(None, {"images": x})[0]
    dets = postprocess(out, r, left, top)
    print(dets)
```

### 使用 Ultralytics 推理（.pt / .onnx）

```python
from ultralytics import YOLO

model = YOLO("base.pt")          # 或 YOLO("mc_vision_v3.onnx")
results = model.predict("frame.png", imgsz=(608, 1152), conf=0.25, iou=0.45)
for r in results:
    for box in r.boxes:
        print(model.names[int(box.cls)], float(box.conf), box.xyxy.tolist())
```

## 局限与注意事项

- 仅在冒险岛怀旧服、固定客户区分辨率（1366×768，截图裁剪 1366×700）的 2D 画面上训练，换分辨率、换游戏版本或 UI 布局可能失效。
- 当前 v3 权重只含 `monster` 一类。
- v3 的真实游戏截图仅覆盖金银岛怪物，非金银岛怪物主要依赖 Cut-Paste 合成数据训练，在真实战斗场景（复杂背景、技能特效、遮挡、运动姿态）下的泛化能力有限；v4 计划补充更多怪物的真实场景截图与标注。
- 画面中怪物重叠、被遮挡或特效覆盖时可能漏检 / 误检。
- v1 / v2 / v3 的输入尺寸不同（960×960 / 640×640 / 608×1152），ONNX 输入为静态形状，不可混用。

## 许可证与数据合规

- **模型许可**：本模型以 **AGPL-3.0** 许可证发布。模型基于 Ultralytics YOLO26 训练，AGPL-3.0 许可要求适用于其代码、架构、训练流程以及由此训练/微调得到的模型（导出的 ONNX 元数据中也写入了 `AGPL-3.0 License`），因此本模型相应采用 AGPL-3.0。
  - 对应完整源码（训练脚本、推理代码等）见：https://github.com/su-zhuzhu/maplestory-classic-vision-model
- **游戏素材**：训练所用冒险岛截图及相关素材的版权归原权利人所有。**不随模型公开发布原始截图或数据集**；如需示例图片，请确认拥有可再分发的权利或使用自绘 / 脱敏示例。
- 本卡片不构成法律意见；正式发布前请根据实际发布范围确认许可合规性。
