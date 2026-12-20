"""位姿级跟踪误差：估计轨迹 vs 真值轨迹。

在检测/关联之外，用三维位置误差衡量「跟得准不准」。
估计轨迹来源可以是：航位推算、滤波输出、或本目录脚本生成的预测轨迹。
"""

from __future__ import annotations

import math
from typing import Sequence


def _rmse(errs: Sequence[float]) -> float:
    if not errs:
        return float("nan")
    return math.sqrt(sum(e * e for e in errs) / len(errs))


def position_error_series(
    gt_xyz: Sequence[Sequence[float]],
    est_xyz: Sequence[Sequence[float]],
) -> list[float]:
    """逐帧欧氏误差（米）。长度不一致时按较短对齐。"""
    n = min(len(gt_xyz), len(est_xyz))
    errs: list[float] = []
    for i in range(n):
        g, e = gt_xyz[i], est_xyz[i]
        d = math.sqrt(
            (float(g[0]) - float(e[0])) ** 2
            + (float(g[1]) - float(e[1])) ** 2
            + (float(g[2]) - float(e[2])) ** 2
        )
        errs.append(d)
    return errs


def summarize_errors(errs: Sequence[float]) -> dict[str, float]:
    if not errs:
        return {
            "n": 0.0,
            "rmse": float("nan"),
            "mean": float("nan"),
            "max": float("nan"),
            "median": float("nan"),
        }
    s = sorted(errs)
    mid = len(s) // 2
    median = s[mid] if len(s) % 2 else 0.5 * (s[mid - 1] + s[mid])
    return {
        "n": float(len(errs)),
        "rmse": _rmse(errs),
        "mean": sum(errs) / len(errs),
        "max": max(errs),
        "median": median,
    }


def const_velocity_track(
    gt_xyz: Sequence[Sequence[float]],
    detect_mask: Sequence[bool] | None = None,
) -> list[tuple[float, float, float]]:
    """匀速模型跟踪（基线）。

    - 初值取真值第 0 帧（模拟首次检出即锁定）
    - 无检测帧：用上一帧速度外推
    - 有检测帧：速度用真值差分校正（相当于理想量测更新）
    detect_mask[i]=True 表示第 i 帧「检出目标」。
    """
    if not gt_xyz:
        return []
    gt = [(float(p[0]), float(p[1]), float(p[2])) for p in gt_xyz]
    n = len(gt)
    if detect_mask is None:
        detect_mask = [True] * n
    est = [gt[0]]
    vel = (0.0, 0.0, 0.0)
    for i in range(1, n):
        prev_gt = gt[i - 1]
        cur_gt = gt[i]
        # 名义帧间速度（仅在有检测时用于更新）
        v_gt = (
            cur_gt[0] - prev_gt[0],
            cur_gt[1] - prev_gt[1],
            cur_gt[2] - prev_gt[2],
        )
        if detect_mask[i]:
            vel = v_gt
        pred = (
            est[-1][0] + vel[0],
            est[-1][1] + vel[1],
            est[-1][2] + vel[2],
        )
        est.append(pred)
    return est


def evaluate_tracking(
    gt_xyz: Sequence[Sequence[float]],
    est_xyz: Sequence[Sequence[float]],
) -> dict[str, float]:
    errs = position_error_series(gt_xyz, est_xyz)
    out = summarize_errors(errs)
    out["ate_rmse"] = out["rmse"]  # 与 trajectory 命名对齐
    return out
