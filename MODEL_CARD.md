---
license: agpl-3.0
library_name: ultralytics
pipeline_tag: object-detection
tags:
  - object-detection
  - yolo
  - yolo26
  - maplestory
---

# MapleStory Classic Vision Model

冒险岛怀旧服（2D 横版卷轴）游戏画面目标检测模型，用于识别场景中的 **怪物（monster）** 与 **绳索（rope）**，为后续自动决策 / 脚本操作提供结构化视觉信息。

> 本文件是面向 Hugging Face 模型主页 / 发布页的 Model Card 草稿。文中所有规格均从 `artifacts/` 下的实际权重与 ONNX 文件核对得出；评估指标取自交付权重（`base.pt`）的最佳轮次验证结果。

## 模型信息

| 项目     | 内容                                                                |
| -------- | ------------------------------------------------------------------- |
| 任务类型 | Object Detection（目标检测）                                        |
| 基础架构 | Ultralytics YOLO26s（`yolo26s.pt` 预训练权重微调）                  |
| 训练框架 | Ultralytics 8.4.249（`ultralytics>=8.4`）                           |
| 输入尺寸 | 640 × 640（v2，固定静态输入）                                       |
| 类别数量 | 2：`0 = monster`，`1 = rope`                                        |
| 模型格式 | PyTorch（`base.pt`）、ONNX（opset 12，simplify=True，静态 batch=1） |
| 推理框架 | Ultralytics / ONNX Runtime                                          |
| 默认阈值 | Confidence = 0.25，NMS IoU = 0.45                                   |
| 适用场景 | 冒险岛怀旧服游戏画面中的怪物与绳索检测                              |

### 版本与文件

| 版本       | 输入尺寸  | 类别          | ONNX 输出形状   | 文件                                                     |
| ---------- | --------- | ------------- | --------------- | -------------------------------------------------------- |
| v1         | 960 × 960 | monster, rope | `[1, 6, 18900]` | `artifacts/v1/base.pt`、`artifacts/v1/mc_vison.onnx`     |
| v2（当前） | 640 × 640 | monster, rope | `[1, 6, 8400]`  | `artifacts/v2/base.pt`、`artifacts/v2/mc_vision_v2.onnx` |

> v1 的 `mc_vison.onnx` 为项目历史拼写；v2 起统一使用 `mc_vision_*` 命名。

## 训练数据

- 数据来源：冒险岛怀旧服（`1366x768` 客户区，裁剪为 `1366x700`）游戏截图，通过自研抓屏脚本采集。
- 数据集规模（v2）：**1314 张**画面帧，共 **14230** 个标注框 —— `monster` 8157 个、`rope` 6073 个。
- 划分方式：随机 8:2 拆分（`seed=42`）—— 训练集 1052 张，验证集 262 张。
- 标注格式：YOLO `class_id cx cy w h`（归一化坐标）。
- 原始截图与标注文件**不随模型分发**（涉及游戏素材版权，见文末许可说明）。

## 训练配置

| 参数       | 值                                                        |
| ---------- | --------------------------------------------------------- |
| Epochs     | 100                                                       |
| Image size | 640                                                       |
| Batch      | 自动选择                                                  |
| 预训练权重 | `yolo26s.pt`（GitHub `ultralytics/assets` v8.4.0）        |
| HSV 增强   | `hsv_h=0.0`（2D 游戏颜色固定，不做色相扰动），`hsv_s=0.1` |
| Mosaic     | 最后 20 轮关闭（`close_mosaic=20`）                       |
| 早停       | `patience=25`                                             |
| 导出       | ONNX opset 12，`simplify=True`，`dynamic=False`           |

## 评估指标

> 验证集为 8:2 随机拆分中的 20%（v2 为 262 张），由 Ultralytics 训练流程自动评估。
> 推理速度为单帧 batch=1、ONNX Runtime 1.32.0 `CPUExecutionProvider`、本机 Intel CPU（12 逻辑线程）下 50 次推理的均值，仅含模型前向，不含预处理 / 后处理 / NMS。

| 指标                         | v1 (960) | v2 (640) |
| ---------------------------- | -------- | -------- |
| Precision                    | 0.979    | 0.971    |
| Recall                       | 0.980    | 0.970    |
| mAP@0.5                      | 0.988    | 0.985    |
| mAP@0.5:0.95                 | 0.829    | 0.827    |
| 推理速度 (ONNX Runtime, CPU) | ~152 ms  | ~58 ms   |

## ONNX 推理说明

以下说明对应 `mc_vision_v2.onnx`（v1 只需把 640 换成 960，输出列数 8400 换成 18900）。

### 预处理

| 步骤             | 说明                                                                                                                                        |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| 颜色通道         | **RGB**（OpenCV 读入默认是 BGR，必须先 `cvtColor(BGR2RGB)`）                                                                                |
| 缩放 / Letterbox | **需要 Letterbox**：等比缩放到 640 × 640 以内，空白处居中填充，填充值 `(114, 114, 114)`（v1/v2 训练时均由 Ultralytics 默认 Letterbox 处理） |
| 归一化           | 仅 `pixel / 255.0` 缩放到 `[0, 1]`，**无** mean/std 归一化                                                                                  |
| 类型 / 布局      | `float32`，NCHW，形状固定为 `[1, 3, 640, 640]`（batch=1，非动态）                                                                           |
| 输入名           | `images`                                                                                                                                    |

### 输出 Tensor 结构

- 输出名 `output0`，形状 **`[1, 6, 8400]`**，即 `[batch, 4 + num_classes, num_anchors]`（8400 = 80² + 40² + 20²，对应 stride 8/16/32）。
- 6 行的含义：
  - `row 0..3`：`cx, cy, w, h`，单位是 **640 × 640 输入图中的像素坐标**（不是归一化值，也不是原图坐标）。
  - `row 4`：`monster` 置信度（已过 sigmoid，范围 0–1）。
  - `row 5`：`rope` 置信度。
- **没有单独的 objectness 列**，也没有坐标解码用的 DFL 分支，直接取用即可。
- **NMS 不包含在模型中**（导出时 `nms` 未启用、`end2end=False`），所有 8400 个 anchor 的原始预测都会输出，需要在推理端自行做阈值过滤 + NMS。

### 后处理

1. 按 `conf > 0.25` 过滤候选框，类别取 `argmax(row 4..5)`。
2. 每个类别内做 NMS，IoU 阈值 `0.45`。
3. 将框从 640 × 640 Letterbox 坐标系映射回原图：
   `x_orig = (x_lb - pad_left) / scale`，`y_orig = (y_lb - pad_top) / scale`，其中 `scale = min(640/w, 640/h)`。

### 最小可运行示例（ONNX Runtime + OpenCV）

```python
import cv2
import numpy as np
import onnxruntime as ort

CLASSES = ["monster", "rope"]
CONF_THRES = 0.25
IOU_THRES = 0.45
IMG_SIZE = 640  # v1 用 960

def letterbox(im, new_size=IMG_SIZE, color=(114, 114, 114)):
    h, w = im.shape[:2]
    r = min(new_size / h, new_size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    dw, dh = (new_size - nw) / 2, (new_size - nh) / 2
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
    x = np.transpose(x, (2, 0, 1))[None]  # 1,3,640,640
    return x, r, left, top

def postprocess(out, r, left, top, orig_w, orig_h):
    pred = out[0]                      # [4 + nc, 8400]
    cx, cy, bw, bh = pred[:4]          # 640x640 letterbox 像素坐标
    scores = pred[4:]                  # [nc, 8400]
    cls_ids = scores.argmax(axis=0)
    confs = scores.max(axis=0)

    keep = confs > CONF_THRES
    cx, cy, bw, bh = cx[keep], cy[keep], bw[keep], bh[keep]
    cls_ids, confs = cls_ids[keep], confs[keep]

    # xywh -> xyxy，并映射回原图
    x1 = (cx - bw / 2 - left) / r
    y1 = (cy - bh / 2 - top) / r
    x2 = (cx + bw / 2 - left) / r
    y2 = (cy + bh / 2 - top) / r

    results = []
    for c in np.unique(cls_ids):
        m = cls_ids == c
        boxes = np.stack([x1[m], y1[m], x2[m] - x1[m], y2[m] - y1[m]], axis=1)
        idx = cv2.dnn.NMSBoxes(boxes.tolist(), confs[m].tolist(),
                               CONF_THRES, IOU_THRES)
        for i in np.array(idx).reshape(-1):
            results.append({
                "class": CLASSES[int(c)],
                "confidence": float(confs[m][i]),
                "bbox": [float(x1[m][i]), float(y1[m][i]),
                         float(x2[m][i]), float(y2[m][i])],
            })
    return results

if __name__ == "__main__":
    session = ort.InferenceSession("mc_vision_v2.onnx",
                                   providers=["CPUExecutionProvider"])
    img = cv2.imread("frame.png")          # 原图，如 1366x700
    x, r, left, top = preprocess(img)
    out = session.run(None, {"images": x})[0]
    dets = postprocess(out, r, left, top, img.shape[1], img.shape[0])
    print(dets)
```

### 使用 Ultralytics 推理（.pt / .onnx）

```python
from ultralytics import YOLO

model = YOLO("base.pt")          # 或 YOLO("mc_vision_v2.onnx")
results = model.predict("frame.png", imgsz=640, conf=0.25, iou=0.45)
for r in results:
    for box in r.boxes:
        print(model.names[int(box.cls)], float(box.conf), box.xyxy.tolist())
```

## 局限与注意事项

- 仅在冒险岛怀旧服、固定客户区分辨率（1366×768，截图裁剪 1366×700）的 2D 画面上训练，换分辨率、换游戏版本或 UI 布局可能失效。
- 当前权重只含 `monster` / `rope` 两类；如后续新增类别，需重新训练并同步更新本卡片中的类别数与 ONNX 输出形状。
- 画面中怪物重叠、被遮挡或特效覆盖时可能漏检 / 误检。
- v1 与 v2 的输入尺寸不同（960 vs 640），ONNX 输入为静态形状，不可混用。

## 许可证与数据合规

- **模型许可**：本模型以 **AGPL-3.0** 许可证发布。模型基于 Ultralytics YOLO26 训练，AGPL-3.0 许可要求适用于其代码、架构、训练流程以及由此训练/微调得到的模型（导出的 ONNX 元数据中也写入了 `AGPL-3.0 License`），因此本模型相应采用 AGPL-3.0。
  - 对应完整源码（训练脚本、推理代码等）见：https://github.com/su-zhuzhu/maplestory-classic-vision-model
- **游戏素材**：训练所用冒险岛截图及相关素材的版权归原权利人所有。**不要随模型公开发布原始截图或数据集**；如需示例图片，请确认拥有可再分发的权利或使用自绘 / 脱敏示例。
- 本卡片不构成法律意见；正式发布前请根据实际发布范围确认许可合规性。
