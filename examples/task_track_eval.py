"""空海协同跟踪评测：逐帧检测 + 跨帧关联 + 性能指标

输入：collect_collab_track 产出的 auv_observer/track_gt（rgb + segmentation）
流程：
  1. 分割掩码 → 每帧 GT 框
  2. YOLO 逐帧预测框
  3. 帧内 IoU 匹配 → 检测 P/R/F1
  4. 跨帧 IoU 关联 → 轨迹段，输出跟踪统计

依赖：numpy、pillow、ultralytics

用法（仓库根目录）：
    python examples/task_track_eval.py \
      examples/out/AirSea-UV/SimpleUnderwater/auv_observer/track_gt

    python examples/task_track_eval.py --demo
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

import numpy as np
from PIL import Image

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from metrics import precision_recall_f1  # noqa: E402

IOU_DET = 0.5
IOU_ASSOC = 0.3


def mask_to_boxes(mask: np.ndarray) -> list[tuple[float, float, float, float]]:
    """分割图 → 框列表。2D 索引图按类；RGB 按颜色块。"""
    boxes: list[tuple[float, float, float, float]] = []
    if mask.ndim == 2:
        for lab in np.unique(mask):
            if lab == 0:
                continue
            ys, xs = np.where(mask == lab)
            if len(xs) == 0:
                continue
            boxes.append(
                (float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1)
            )
        return boxes
    rgb = mask[..., :3].astype(np.int32)
    quant = (rgb // 16) * 16
    h, w = mask.shape[:2]
    flat = quant.reshape(-1, 3)
    colors, inv = np.unique(flat, axis=0, return_inverse=True)
    inv = inv.reshape(h, w)
    for i, col in enumerate(colors):
        if int(col.sum()) < 30:
            continue
        ys, xs = np.where(inv == i)
        if len(xs) < 16:
            continue
        boxes.append(
            (float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1)
        )
    return boxes


def iou_xyxy(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_det(
    preds: list, gts: list, thresh: float = IOU_DET
) -> list[bool]:
    pairs = []
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            v = iou_xyxy(p, g)
            if v >= thresh:
                pairs.append((v, i, j))
    pairs.sort(reverse=True)
    used_p: set[int] = set()
    used_g: set[int] = set()
    matched = [False] * len(preds)
    for _v, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matched[i] = True
    return matched


def center(b) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def associate_tracks(
    frame_boxes: list[list[tuple]], thresh: float = IOU_ASSOC
) -> list[list[tuple[int, int, tuple]]]:
    """跨帧贪心关联（IoU）。"""
    return _associate_tracks_v2(frame_boxes, thresh)


def _associate_tracks_v2(
    frame_boxes: list[list[tuple]], thresh: float = IOU_ASSOC
) -> list[list[tuple[int, int, tuple]]]:
    next_id = 0
    # track_id -> last (frame, box)
    active: dict[int, tuple[int, tuple]] = {}
    tracks: dict[int, list[tuple[int, int, tuple]]] = defaultdict(list)
    ends: dict[int, int] = {}

    for f, boxes in enumerate(frame_boxes):
        matched_t: set[int] = set()
        matched_b: set[int] = set()
        cands = []
        for tid, (_lf, lb) in active.items():
            for bi, b in enumerate(boxes):
                v = iou_xyxy(lb, b)
                if v >= thresh:
                    cands.append((v, tid, bi))
        cands.sort(reverse=True)
        for _v, tid, bi in cands:
            if tid in matched_t or bi in matched_b:
                continue
            matched_t.add(tid)
            matched_b.add(bi)
            tracks[tid].append((f, bi, boxes[bi]))
            active[tid] = (f, boxes[bi])
        # 断开：本帧未匹配的 active
        for tid in list(active.keys()):
            if tid not in matched_t:
                ends[tid] = f
                del active[tid]
        # 新 track
        for bi, b in enumerate(boxes):
            if bi not in matched_b:
                tid = next_id
                next_id += 1
                tracks[tid].append((f, bi, b))
                active[tid] = (f, b)

    # 输出列表形式，按首帧排序
    out = [tracks[tid] for tid in sorted(tracks.keys(), key=lambda t: tracks[t][0][0])]
    return out


def list_rgb_seg(seq_dir: str) -> list[tuple[str, str]]:
    rgb_dir = os.path.join(seq_dir, "rgb", "cam0", "data")
    seg_dir = os.path.join(seq_dir, "segmentation", "cam0", "data")
    if not (os.path.isdir(rgb_dir) and os.path.isdir(seg_dir)):
        raise FileNotFoundError(f"need rgb/ and segmentation/ under {seq_dir}")
    rgb = {os.path.basename(p) for p in os.listdir(rgb_dir)}
    seg = {os.path.basename(p) for p in os.listdir(seg_dir)}
    both = sorted(rgb & seg)
    return [
        (os.path.join(rgb_dir, f), os.path.join(seg_dir, f)) for f in both
    ]


def evaluate(seq_dir: str, max_frames: int = 30) -> dict:
    from ultralytics import YOLO

    pairs = list_rgb_seg(seq_dir)[:max_frames]
    print(f"frames: {len(pairs)} (cap {max_frames})")
    model = YOLO("yolov8n.pt")

    det_matched: list[bool] = []
    n_gt = 0
    frame_boxes_pred: list[list[tuple]] = []

    for i, (rgb_p, seg_p) in enumerate(pairs):
        gts = mask_to_boxes(np.asarray(Image.open(seg_p)))
        results = model(rgb_p, verbose=False, conf=0.05)
        preds: list[tuple] = []
        for r in results:
            for b in r.boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                preds.append((float(x1), float(y1), float(x2), float(y2)))
        frame_boxes_pred.append(preds)
        m = match_det(preds, gts)
        det_matched.extend(m)
        n_gt += len(gts)
        if (i + 1) % 5 == 0 or i == 0:
            print(f"  [{i+1}/{len(pairs)}] gt={len(gts)} pred={len(preds)} hit={sum(m)}")

    det = precision_recall_f1(det_matched, n_gt)
    tracks = _associate_tracks_v2(frame_boxes_pred, IOU_ASSOC)
    # 跟踪统计
    lens = [len(t) for t in tracks]
    n_frames = len(pairs)
    frames_covered = set()
    for t in tracks:
        for fi, _bi, _b in t:
            frames_covered.add(fi)
    # 轨迹断裂次数：相邻 track 首帧间隔 > 1 视为可能同目标分裂（启发式：此处只报段数）
    track_metrics = {
        "n_tracks": float(len(tracks)),
        "mean_track_len": float(np.mean(lens)) if lens else 0.0,
        "max_track_len": float(np.max(lens)) if lens else 0.0,
        "frame_coverage": float(len(frames_covered) / n_frames) if n_frames else 0.0,
    }
    return {
        "frames": float(n_frames),
        "det": det,
        "track": track_metrics,
        "iou_det": IOU_DET,
        "iou_assoc": IOU_ASSOC,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Collab tracking eval: YOLO + association")
    ap.add_argument("sequence", nargs="?", help="auv_observer/track_gt 目录")
    ap.add_argument("--max-frames", type=int, default=30)
    ap.add_argument("--demo", action="store_true", help="仅测关联器（合成框）")
    args = ap.parse_args()

    if args.demo:
        # 两帧两个框，应关联成 1 条轨迹
        fb = [
            [(10.0, 10.0, 50.0, 50.0), (100.0, 10.0, 140.0, 50.0)],
            [(12.0, 12.0, 52.0, 52.0), (102.0, 10.0, 142.0, 50.0)],
            [(14.0, 14.0, 54.0, 54.0)],
        ]
        tracks = _associate_tracks_v2(fb, IOU_ASSOC)
        print(f"demo tracks={len(tracks)} lens={[len(t) for t in tracks]}")
        return 0

    if not args.sequence:
        print("error: provide observer sequence dir or --demo")
        return 2

    try:
        import ultralytics  # noqa: F401
    except Exception as e:
        print("需要 ultralytics/torch:", e)
        return 1

    r = evaluate(os.path.abspath(args.sequence), args.max_frames)
    det = r["det"]
    tr = r["track"]
    print()
    print("=== Detection (per-frame) ===")
    print(f"  Precision = {det['precision']:.4f}")
    print(f"  Recall    = {det['recall']:.4f}")
    print(f"  F1        = {det['f1']:.4f}")
    print(f"  TP={int(det['tp'])} FP={int(det['fp'])} FN={int(det['fn'])}")
    print("=== Tracking (cross-frame) ===")
    print(f"  n_tracks       = {int(tr['n_tracks'])}")
    print(f"  mean_track_len = {tr['mean_track_len']:.2f} frames")
    print(f"  max_track_len  = {int(tr['max_track_len'])} frames")
    print(f"  frame_coverage = {tr['frame_coverage']:.3f}")
    print(f"  IoU det/assoc  = {r['iou_det']}/{r['iou_assoc']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
