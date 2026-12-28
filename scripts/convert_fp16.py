# -*- coding: utf-8 -*-
"""
把已导出的 FP32 ONNX（如 artifacts/v3/mc_vision_v3s.onnx）转换为 FP16 ONNX，供 DirectML / GPU 推理。

特点：
  * 输入输出保持 FP32 与原始固定形状不变（如 [1, 3, 608, 1152]），调用方预处理/后处理无需改动；
  * 模型内部权重与计算全部转为 FP16，DirectML 可直接走 FP16 算子与更低的显存带宽；
  * 使用 onnxruntime.transformers.float16 转换器（正确处理 opset 12 Resize 的 float scales 等类型约束）；
  * 修正转换器插入在图尾的输入 Cast 节点顺序，使模型通过 onnx.checker 校验。

用法：
    python scripts/convert_fp16.py artifacts/v3/mc_vision_v3s.onnx artifacts/v3/mc_vision_v3s_fp16.onnx
依赖：onnx、onnxruntime（onnxruntime-directml 已自带 transformers.float16）
"""

from __future__ import annotations

import argparse
import heapq
import warnings
from collections import defaultdict
from pathlib import Path

import onnx
from onnxruntime.transformers import float16 as ort_f16


def topo_sort(graph: onnx.GraphProto) -> None:
    """按依赖关系对节点拓扑排序（尽量保持原有顺序），修复 ORT 转换器把输入 Cast 放到图尾的问题。"""
    producer = {o: i for i, n in enumerate(graph.node) for o in n.output}
    indeg = [0] * len(graph.node)
    adj: dict[int, list[int]] = defaultdict(list)
    for i, n in enumerate(graph.node):
        deps = {producer[x] for x in n.input if x in producer}
        indeg[i] = len(deps)
        for d in deps:
            adj[d].append(i)
    heap = [i for i in range(len(graph.node)) if indeg[i] == 0]
    heapq.heapify(heap)
    order: list[int] = []
    while heap:
        i = heapq.heappop(heap)
        order.append(i)
        for j in adj[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                heapq.heappush(heap, j)
    if len(order) != len(graph.node):
        raise RuntimeError("ONNX 图存在循环依赖，无法拓扑排序")
    nodes = list(graph.node)
    del graph.node[:]
    for i in order:
        graph.node.append(nodes[i])


def dims_of(tensor: onnx.ValueInfoProto) -> list[int | str]:
    return [int(d.dim_value) if d.HasField("dim_value") and d.dim_value > 0 else (d.dim_param or "?")
            for d in tensor.type.tensor_type.shape.dim]


def convert(src: Path, dst: Path, keep_io_types: bool = True) -> None:
    model = onnx.load(str(src))
    in_before = [(i.name, dims_of(i)) for i in model.graph.input]
    out_before = [(o.name, dims_of(o)) for o in model.graph.output]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 小权重被截断到 fp16 最小正数等提示，属正常现象
        model16 = ort_f16.convert_float_to_float16(model, keep_io_types=keep_io_types)
    topo_sort(model16.graph)
    onnx.checker.check_model(model16)

    in_after = [(i.name, dims_of(i)) for i in model16.graph.input]
    out_after = [(o.name, dims_of(o)) for o in model16.graph.output]
    if in_before != in_after or out_before != out_after:
        raise RuntimeError(f"转换后输入输出形状发生变化：{in_before} -> {in_after}, {out_before} -> {out_after}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model16, str(dst))
    n_fp16 = sum(1 for i in model16.graph.initializer if i.data_type == onnx.TensorProto.FLOAT16)
    n_cast = sum(1 for n in model16.graph.node if n.op_type == "Cast")
    print(f"[fp16] 已保存：{dst}（{dst.stat().st_size / 1024 / 1024:.1f} MB）")
    print(f"[fp16] 输入 {in_after}，输出 {out_after}，fp16 权重 {n_fp16} 个，Cast 节点 {n_cast} 个")


def main() -> int:
    ap = argparse.ArgumentParser(description="将 FP32 ONNX 转换为 FP16 ONNX（输入输出保持 FP32）")
    ap.add_argument("src", type=Path, help="输入 FP32 ONNX 路径")
    ap.add_argument("dst", type=Path, nargs="?", help="输出 FP16 ONNX 路径（默认：<src 同名>_fp16.onnx）")
    ap.add_argument("--fp16-io", action="store_true", help="输入输出也用 FP16（默认保持 FP32）")
    args = ap.parse_args()
    dst = args.dst or args.src.with_name(args.src.stem + "_fp16.onnx")
    convert(args.src, dst, keep_io_types=not args.fp16_io)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
