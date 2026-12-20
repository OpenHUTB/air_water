"""将 dataset_norm 序列导出为 HuggingFace 数据集布局（可选上传）

不依赖 `datasets` 库：本地生成 HF 兼容目录 + meta；
若已安装 huggingface_hub 且提供 token/仓库名，可自动上传。

导出结构（每个序列）：
    <out_name>/
      dataset_info.json
      meta/settings.json
      annotations.csv          # 每行一个样本索引
      sequences/<world>/<agent>/<track>/...   # 原始文件拷贝或符号说明

用法（仓库根目录）：
    # 仅本地导出
    python examples/export_huggingface.py \
      examples/out_big1/AirSea-UV/SimpleUnderwater/auv_target/track_gt \
      --name airwater_track_gt_sample

    # 导出并上传（需 pip install huggingface_hub 且已 login）
    python examples/export_huggingface.py <seq> --name my-dataset --push
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from datetime import datetime, timezone

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _count_files(seq_dir: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for root, _dirs, files in os.walk(seq_dir):
        for fn in files:
            rel = os.path.relpath(root, seq_dir).replace("\\", "/")
            counts[rel] = counts.get(rel, 0) + 1
    return counts


def export_sequence(
    seq_dir: str,
    out_root: str,
    name: str,
    copy_files: bool = True,
) -> str:
    seq_dir = os.path.abspath(seq_dir)
    if not os.path.isfile(os.path.join(seq_dir, "settings.json")):
        raise FileNotFoundError(f"not a dataset_norm sequence: {seq_dir}")

    dest = os.path.join(out_root, name)
    os.makedirs(dest, exist_ok=True)

    # 序列内容
    seq_dst = os.path.join(dest, "sequences", os.path.basename(seq_dir))
    # 用 world/agent/track 中间层：直接整树拷到 sequences/ 下保持相对结构
    # 序列目录本身是 .../world/agent/track，我们拷到 sequences/ 的父级结构
    parts = seq_dir.replace("\\", "/").split("/")
    # 取最后三级 world/agent/track
    if len(parts) >= 3:
        world, agent, track = parts[-3], parts[-2], parts[-1]
        seq_dst = os.path.join(dest, "sequences", world, agent, track)
    else:
        seq_dst = os.path.join(dest, "sequences", os.path.basename(seq_dir))

    if copy_files:
        if os.path.exists(seq_dst):
            shutil.rmtree(seq_dst)
        shutil.copytree(seq_dir, seq_dst)
    else:
        os.makedirs(seq_dst, exist_ok=True)
        with open(os.path.join(seq_dst, "SOURCE_PATH.txt"), "w", encoding="utf-8") as f:
            f.write(seq_dir + "\n")

    # meta
    meta_dir = os.path.join(dest, "meta")
    os.makedirs(meta_dir, exist_ok=True)
    shutil.copy2(
        os.path.join(seq_dir, "settings.json"),
        os.path.join(meta_dir, "settings.json"),
    )

    counts = _count_files(seq_dir)
    info = {
        "name": name,
        "description": "AirSea-UV subset exported from dataset_norm sequence",
        "version": "1.0.0",
        "created": datetime.now(timezone.utc).isoformat(),
        "source_sequence": seq_dir,
        "file_counts_by_dir": counts,
        "license": "cc-by-4.0",
        "task_categories": ["robotics", "underwater", "tracking"],
        "modality": ["rgb", "segmentation", "pose", "imu"],
    }
    with open(os.path.join(dest, "dataset_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    # 简单 annotations 索引：列出图像对
    rgb_dir = os.path.join(seq_dst, "rgb", "cam0", "data")
    seg_dir = os.path.join(seq_dst, "segmentation", "cam0", "data")
    if not copy_files:
        rgb_dir = os.path.join(seq_dir, "rgb", "cam0", "data")
        seg_dir = os.path.join(seq_dir, "segmentation", "cam0", "data")
    ann_path = os.path.join(dest, "annotations.csv")
    with open(ann_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "rgb_file", "seg_file", "timestamp_ns"])
        if os.path.isdir(rgb_dir) and os.path.isdir(seg_dir):
            rgb_files = {os.path.basename(p) for p in os.listdir(rgb_dir)}
            seg_files = {os.path.basename(p) for p in os.listdir(seg_dir)}
            for i, fn in enumerate(sorted(rgb_files & seg_files)):
                w.writerow([i, fn, fn, fn.replace(".png", "")])
        else:
            w.writerow([0, "", "", ""])

    return dest


def push_to_hub(local_dir: str, repo_id: str, token: str | None = None) -> None:
    try:
        from huggingface_hub import HfApi
    except ImportError as e:
        raise RuntimeError("需要 pip install huggingface_hub 才能上传") from e

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=local_dir,
        path_in_repo="",
        commit_message="Export from air_water dataset_norm",
    )
    print(f"uploaded: https://huggingface.co/datasets/{repo_id}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Export sequence for HuggingFace")
    ap.add_argument("sequence", help="dataset_norm 序列目录")
    ap.add_argument("--name", default="airwater_sequence", help="导出文件夹名")
    ap.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_export"),
        help="导出根目录",
    )
    ap.add_argument(
        "--no-copy", action="store_true", help="只记录路径，不拷贝大数据文件"
    )
    ap.add_argument("--push", action="store_true", help="导出后上传到 HuggingFace")
    ap.add_argument("--repo-id", default=None, help="hf 用户/组织/数据集名，如 OpenHUTB/air_water")
    ap.add_argument("--token", default=None, help="HF token（或用环境变量 HF_TOKEN）")
    args = ap.parse_args()

    dest = export_sequence(
        args.sequence, args.out, args.name, copy_files=not args.no_copy
    )
    print(f"exported: {dest}")
    print(f"  dataset_info.json / annotations.csv / sequences/")

    if args.push:
        repo_id = args.repo_id
        if not repo_id:
            print("error: --push 需要 --repo-id 用户/数据集名")
            return 2
        token = args.token or os.environ.get("HF_TOKEN")
        push_to_hub(dest, repo_id, token)
    else:
        print("未上传。若要上传：加 --push --repo-id <user/dataset>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
