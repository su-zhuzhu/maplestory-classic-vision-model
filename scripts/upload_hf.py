# -*- coding: utf-8 -*-
"""
upload_hf.py —— 把交付权重、ONNX 和模型卡上传到 Hugging Face 模型仓库。

上传内容：
  * MODEL_CARD.md          -> 仓库根目录 README.md（Hugging Face 默认渲染）
  * artifacts/<version>/*  -> 仓库 <version>/ 目录（如 v2/base.pt、v2/mc_vision_v2.onnx）
  * 可选 artifacts/v1/*    -> 仓库 v1/ 目录

用法（项目根目录下，先登录或设置 HF_TOKEN）：
    hf auth login
    python scripts/upload_hf.py <HF_USERNAME>/maplestory-classic-vision-model
    python scripts/upload_hf.py <HF_USERNAME>/maplestory-classic-vision-model --include-v1
    python scripts/upload_hf.py <HF_USERNAME>/maplestory-classic-vision-model --dry-run

依赖：huggingface_hub（pip install -U huggingface_hub）
"""

from __future__ import annotations

import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_CARD = PROJECT_ROOT / "MODEL_CARD.md"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="上传模型交付文件与模型卡到 Hugging Face")
    parser.add_argument("repo_id", help="模型仓库 ID，格式 <用户名>/<仓库名>")
    parser.add_argument("--version", default="v2", help="上传 artifacts/<version> 目录（默认 v2）")
    parser.add_argument("--include-v1", action="store_true", help="同时上传 artifacts/v1")
    parser.add_argument("--token", default=None, help="Hugging Face Token（默认读取 HF_TOKEN 或本地登录缓存）")
    parser.add_argument("--private", action="store_true", help="仓库不存在时创建为私有仓库")
    parser.add_argument("--dry-run", action="store_true", help="只打印将上传的文件，不执行上传")
    return parser.parse_args()


def collect_versions(version: str, include_v1: bool) -> list[str]:
    versions = [version]
    if include_v1 and "v1" not in versions:
        versions.append("v1")
    return versions


def main() -> int:
    args = parse_args()

    if not MODEL_CARD.is_file():
        print(f"[启动失败] 找不到模型卡：{MODEL_CARD}")
        return 2

    versions = collect_versions(args.version, args.include_v1)
    folders: list[tuple[str, Path, list[Path]]] = []
    for ver in versions:
        folder = ARTIFACTS_DIR / ver
        if not folder.is_dir():
            print(f"[启动失败] 找不到产物目录：{folder}")
            return 2
        files = sorted(p for p in folder.iterdir() if p.is_file())
        if not files:
            print(f"[启动失败] 产物目录为空：{folder}")
            return 2
        folders.append((ver, folder, files))

    print(f"[上传] 仓库：{args.repo_id}")
    print(f"[上传] 模型卡：{MODEL_CARD.relative_to(PROJECT_ROOT)} -> README.md")
    for ver, folder, files in folders:
        print(f"[上传] {folder.relative_to(PROJECT_ROOT)} -> {ver}/（{len(files)} 个文件）")
        for f in files:
            print(f"    - {f.name}（{f.stat().st_size / 1024 / 1024:.1f} MB）")

    if args.dry_run:
        print("[上传] dry-run，未执行上传。")
        return 0

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("[启动失败] 缺少 huggingface_hub，请先安装：pip install -U huggingface_hub")
        return 2

    api = HfApi(token=args.token)
    try:
        repo_url = api.create_repo(
            repo_id=args.repo_id,
            repo_type="model",
            private=args.private,
            exist_ok=True,
        )
        print(f"[上传] 仓库就绪：{repo_url}")

        api.upload_file(
            path_or_fileobj=str(MODEL_CARD),
            path_in_repo="README.md",
            repo_id=args.repo_id,
            repo_type="model",
            commit_message="Update model card",
        )
        print("[上传] 模型卡完成")

        for ver, folder, _ in folders:
            api.upload_folder(
                folder_path=str(folder),
                path_in_repo=ver,
                repo_id=args.repo_id,
                repo_type="model",
                commit_message=f"Upload {ver} artifacts",
            )
            print(f"[上传] {ver} 产物完成：{repo_url}/tree/main/{ver}")
    except Exception as exc:
        print(f"[启动失败] 上传失败：{type(exc).__name__}: {exc}")
        return 2

    print(f"[上传] 全部完成：{repo_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
