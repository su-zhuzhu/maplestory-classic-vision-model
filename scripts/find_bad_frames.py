# -*- coding: utf-8 -*-
"""
find_bad_frames.py —— 找出 raw 目录里“有对应 json 且 shapes 为空”的 png，移动到 raw/bad，
并把对应的空标签 json 一并删除。

规则：
  * 递归扫描 raw 下所有 .png（跳过 raw/bad 本身）；
  * 同目录下必须有同名的 .json，没有就跳过（不动）；
  * json 解析失败或没有 shapes 字段也跳过；
  * json 里 "shapes": []（空列表）的 png 移动到 raw/bad（目标有同名文件时自动加 _1、_2 后缀，不覆盖），
    随后删除该 json；
  * 最后清理：raw 下（跳过 raw/bad）所有 shapes 为空、且已经没有对应 png 的 json 也一并删除
    （用于清掉之前手动/提前移走 png 后遗留的空标签 json）。

用法（项目根目录下）：
    python scripts/find_bad_frames.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "raw"
BAD_DIR = RAW_DIR / "bad"


def unique_dest(bad_dir: Path, name: str) -> Path:
    dest = bad_dir / name
    stem, suffix = Path(name).stem, Path(name).suffix
    i = 1
    while dest.exists():
        dest = bad_dir / f"{stem}_{i}{suffix}"
        i += 1
    return dest


def main() -> int:
    if not RAW_DIR.is_dir():
        print(f"[启动失败] 找不到目录：{RAW_DIR}")
        return 2

    bad_dir_resolved = BAD_DIR.resolve()
    moved = 0
    deleted_json = 0
    skipped_no_json = 0
    skipped_bad_json = 0

    # 1. 有 json 且 shapes 为空的 png -> 移到 raw/bad，并删除其 json
    for png in sorted(RAW_DIR.rglob("*.png")):
        if bad_dir_resolved in png.resolve().parents:
            continue
        json_path = png.with_suffix(".json")
        if not json_path.is_file():
            skipped_no_json += 1
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            print(f"[跳过] json 解析失败：{json_path}（{exc}）")
            skipped_bad_json += 1
            continue
        shapes = data.get("shapes")
        if isinstance(shapes, list) and len(shapes) == 0:
            BAD_DIR.mkdir(parents=True, exist_ok=True)
            dest = unique_dest(BAD_DIR, png.name)
            shutil.move(str(png), str(dest))
            json_path.unlink()
            moved += 1
            deleted_json += 1
            print(f"[移动] {png.relative_to(PROJECT_ROOT)} -> {dest.relative_to(PROJECT_ROOT)}  （已删除 {json_path.name}）")

    # 2. 清理：shapes 为空且没有对应 png 的遗留 json
    for json_path in sorted(RAW_DIR.rglob("*.json")):
        if bad_dir_resolved in json_path.resolve().parents:
            continue
        try:
            data = json.loads(json_path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        shapes = data.get("shapes")
        if isinstance(shapes, list) and len(shapes) == 0 and not json_path.with_suffix(".png").exists():
            json_path.unlink()
            deleted_json += 1
            print(f"[删除遗留空标签] {json_path.relative_to(PROJECT_ROOT)}")

    print("=" * 60)
    print(f"共移动 {moved} 张空标签 png 到 {BAD_DIR}")
    print(f"共删除 {deleted_json} 个空标签 json")
    print(f"没有对应 json 而跳过：{skipped_no_json} 张")
    print(f"json 解析失败或缺少 shapes 而跳过：{skipped_bad_json} 个")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
