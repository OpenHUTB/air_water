"""位姿级跟踪评测：目标真值 vs 估计轨迹

不依赖 YOLO。从序列读取 auv_target 真值轨迹，生成/读取估计轨迹后计算
逐帧三维误差（RMSE / mean / max）。

模式：
  --demo          合成数据自检
  --selfcheck     真值 + 小噪声（应得到小误差）
  --cv            匀速模型基线（在真值上打随机丢检掩码）
  --est <csv>     外部估计轨迹（t,x,y,z 或 x,y,z）

用法（仓库根目录）：
    python examples/eval_track_vs_pose.py --demo
    python examples/eval_track_vs_pose.py \
      examples/out_big1/AirSea-UV/SimpleUnderwater/auv_target/track_gt --cv
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from metrics.tracking import const_velocity_track, evaluate_tracking  # noqa: E402


def load_pose_xyz(seq_dir: str) -> np.ndarray:
    path = os.path.join(seq_dir, "pose_groundtruth", "data.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if len(row) >= 4:
                rows.append([float(row[1]), float(row[2]), float(row[3])])
    if not rows:
        raise ValueError(f"empty pose: {path}")
    return np.asarray(rows, dtype=float)


def load_est_csv(path: str) -> np.ndarray:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r, None)
        start = 1 if header and "timestamp" in header[0].lower() else 0
        # 若首列是时间，取后三列
        data = list(r) if start else [header] + list(r) if header else []
        for row in data:
            if len(row) >= 4:
                rows.append([float(row[-3]), float(row[-2]), float(row[-1])])
            elif len(row) == 3:
                rows.append([float(row[0]), float(row[1]), float(row[2])])
    if not rows:
        raise ValueError(f"cannot parse est: {path}")
    return np.asarray(rows, dtype=float)


def as_list(a: np.ndarray) -> list[tuple[float, float, float]]:
    return [(float(x), float(y), float(z)) for x, y, z in a]


def main() -> int:
    ap = argparse.ArgumentParser(description="Pose-level tracking error vs GT")
    ap.add_argument("sequence", nargs="?", help="含 pose_groundtruth/ 的目标序列目录")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--selfcheck", action="store_true", help="真值+噪声")
    ap.add_argument("--cv", action="store_true", help="匀速基线 + 随机丢检")
    ap.add_argument("--est", default=None, help="外部估计轨迹 CSV")
    ap.add_argument("--noise", type=float, default=0.05, help="selfcheck 噪声 std (m)")
    ap.add_argument("--drop", type=float, default=0.3, help="cv 模式丢检比例 0~1")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    if args.demo or (not args.sequence and not args.est):
        t = np.linspace(0, 20, 400)
        gt = np.column_stack([t, 0.5 * np.sin(0.4 * t), -8 * np.ones_like(t)])
        print("demo: synthetic 3D trajectory")
        mode = "cv"
        est = const_velocity_track(as_list(gt), detect_mask=None)
        est_a = np.asarray(est)
    else:
        if not args.sequence:
            print("error: provide sequence dir or --demo")
            return 2
        gt = load_pose_xyz(os.path.abspath(args.sequence))
        print(f"gt poses: {len(gt)}")
        if args.est:
            est_a = load_est_csv(os.path.abspath(args.est))
            mode = "external_est"
        elif args.selfcheck:
            noise = rng.normal(0.0, args.noise, size=gt.shape)
            est_a = gt + noise
            mode = "selfcheck+noise"
        elif args.cv:
            mask = rng.random(len(gt)) > args.drop
            est_a = np.asarray(const_velocity_track(as_list(gt), detect_mask=mask))
            mode = f"const_velocity drop={args.drop:.0%}"
        else:
            print("error: choose --cv / --selfcheck / --est")
            return 2

    stats = evaluate_tracking(as_list(gt), as_list(est_a))
    print(f"mode: {mode}")
    print(f"  n     = {int(stats['n'])}")
    print(f"  RMSE  = {stats['rmse']:.4f} m")
    print(f"  mean  = {stats['mean']:.4f} m")
    print(f"  max   = {stats['max']:.4f} m")
    print(f"  median= {stats['median']:.4f} m")
    return 0


if __name__ == "__main__":
    sys.exit(main())
