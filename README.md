# Maplestory Classic Vision Model

设计理念受 Tesla FSD 纯视觉感知路线启发，仅通过游戏画面获取环境信息，利用计算机视觉模型识别怪物、绳索、地形边缘和台阶等关键游戏对象，并将识别结果转化为结构化场景信息，为后续自主决策与游戏操作提供视觉基础。

**画面采集 → 帧筛选 → 数据标注 → YOLO 训练 → ONNX 导出**。

模型基于 Ultralytics YOLO（ `yolo26s.pt`），数据集标注 `monster` / `rope`

## 目录结构

```
.
├── scripts/                    # 本地（Windows）数据采集与整理脚本
│   ├── game_capture.py         #   游戏窗口抓屏核心：Win32 定位客户区 + dxcam/mss 抓屏
│   ├── record_game.py          #   自动录制游戏画面（仅前台时录制，离开前台自动暂停）
│   ├── pick_diverse_frames.py  #   按画面差异贪心挑选 N 张代表性帧
│   └── find_bad_frames.py      #   找出空标注 json 对应的图片，移到 raw/bad
├── launchers/                  # 云端训练单文件脚本（整段复制到 Notebook 即可运行）
│   ├── colab_train.py          #   Google Colab：从头训练
│   ├── colab_finetune.py       #   Google Colab：以 base.pt 为底模微调
│   ├── dsw_train.py            #   阿里云 DSW：从头训练
│   └── dsw_finetune.py         #   阿里云 DSW：以 base.pt 为底模微调
├── raw/                        # 录制的原始帧与标注 json（不入库）
├── datasets/                   # 整理后的 YOLO 数据集（不入库）
├── artifacts/                  # 训练输出与交付文件 base.pt / mc_vison.onnx（不入库）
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

启动游戏（窗口客户区需为 `1366x768`，标题包含 `冒险岛怀旧服`，可用 `--title` 修改），然后：

```bash
python scripts/record_game.py
# 可选参数
python scripts/record_game.py --interval 1.0 --roi 0 0 1366 700 --out-dir raw
```

- 游戏在前台时按间隔截图保存到 `raw/`；切出游戏自动暂停、切回自动继续
- 默认裁剪客户区 `0 0 1366 700`（去掉底部 UI），时间戳命名 `frame_YYYYMMDD_HHMMSS_mmm.png`
- 终端 `Ctrl+C` 结束录制

### 2. 清洗与筛选

```bash
# 删除 / 移走空标注（label json 中 shapes 为空）的帧
python scripts/find_bad_frames.py

# 从 raw/ 中挑选画面差异最大的 N 张，复制到 raw/picked
python scripts/pick_diverse_frames.py raw/picked --count 100
```

筛选后的图片使用标注工具（JSON 格式，`shapes` 字段）完成标注，并转换为 YOLO 格式（图片 + 同名 `.txt` 标签 + `classes.txt`），打包为 `data.zip` 上传到云端。

### 3. 云端训练

训练脚本均为**单文件**，把整个文件内容复制到 Colab / DSW Notebook 单元格即可运行；也可以在项目根目录终端直接执行（如 `python launchers/dsw_train.py`）。路径与超参数在文件顶部的「配置」区修改。

| 脚本                          | 平台         | 方式     | 说明                                                                              |
| ----------------------------- | ------------ | -------- | --------------------------------------------------------------------------------- |
| `launchers/dsw_train.py`      | 阿里云 DSW   | 从头训练 | **当前主用**，版本号 `VERSION = "v2"`；pip 走阿里云镜像，预训练权重走国内加速镜像 |
| `launchers/dsw_finetune.py`   | 阿里云 DSW   | 微调     | 以 `artifacts/v1/base.pt` 为底模，用新数据微调                                    |
| `launchers/colab_train.py`    | Google Colab | 从头训练 | 结束后自动下载 `base.pt` 与 `mc_vison.onnx`                                       |
| `launchers/colab_finetune.py` | Google Colab | 微调     | 工作目录独立为 `/content/v2`，不覆盖底模                                          |

DSW 默认输入输出路径（以 `dsw_train.py` 为例）：

```
/mnt/data/maplestory-classic-vision-data/data.zip   原始数据
datasets/v2/yolo            整理后的 YOLO 数据集（原图解压到 datasets/v2/yolo_raw）
artifacts/v2/v2             训练输出（weights/best.pt）
artifacts/v2/base.pt        交付权重
artifacts/v2/mc_vision_v2.onnx  交付 ONNX（opset 12）
weights/yolo26s.pt          预训练权重缓存
```

主要训练参数：`EPOCHS=100`，`IMGSZ=640`，`VAL_RATIO=0.2`（8:2 拆分，`SEED=42`），`HSV_H=0` / `HSV_S=0.1`（2D 游戏颜色固定，不做色相扰动），`CLOSE_MOSAIC=20`，`PATIENCE=25`。

## 版本说明

- **v1**：类别 `monster`、`rope`，交付文件 `artifacts/v1/base.pt`、`artifacts/v1/mc_vison.onnx`
- **v2（当前）**：类别 `monster`、`rope`，输入尺寸 640 × 640，数据集 `datasets/v2`，产物 `artifacts/v2`，ONNX 命名 `mc_vision_v2.onnx`。`dsw_train.py` 中数据/产物路径与交付文件名统一由 `VERSION` 常量控制，升级版本只需改这一处。
