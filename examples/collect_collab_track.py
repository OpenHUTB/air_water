"""空海协同跟踪数据采集：目标 AUV + 观测 AUV + 空中 UAV

任务背景（对应 #28 典型任务「跟踪 / 空海协同」）：
  - auv_target：水下运动目标（提供真值轨迹）
  - auv_observer：带 RGB 与语义分割的观测平台（视觉跟踪输入）
  - uav0：空中平台，记录位姿以构成空海协同场景上下文

依赖：holoocean、numpy、pillow

用法（仓库根目录）：
    python examples/collect_collab_track.py --headless --seconds 6

产物：
    examples/out/AirSea-UV/SimpleUnderwater/
        auv_target/track_gt/   {pose_groundtruth, imu0}
        auv_observer/track_gt/ {pose_groundtruth, rgb, segmentation}
        uav0/track_gt/         {pose_groundtruth}
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
from PIL import Image

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from dataset_norm import SequenceWriter, Settings  # noqa: E402

try:
    from ._common import AUV_FORWARD, AUV_IDLE, rot_to_quat_wxyz, t_to_ns
except ImportError:
    from _common import AUV_FORWARD, AUV_IDLE, rot_to_quat_wxyz, t_to_ns

WORLD = "SimpleUnderwater"  # 默认；可用 --world 覆盖
TICKS_PER_SEC = 30
CAM_HZ = 5
CAM_SIZE = 256
SAVE_EVERY = max(1, TICKS_PER_SEC // CAM_HZ)
UAV_ALTITUDE_CM = 2000.0


def make_scenario(world: str) -> dict:
    return {
        "name": "collect_collab_track",
        "world": world,
        "package_name": "Ocean",
        "main_agent": "auv_target",
        "ticks_per_sec": TICKS_PER_SEC,
        "agents": [
            {
                "agent_name": "auv_target",
                "agent_type": "HoveringAUV",
                "control_scheme": 0,
                "location": [0.0, 0.0, -8.0],
                "sensors": [
                    {"sensor_type": "PoseSensor"},
                    {
                        "sensor_type": "IMUSensor",
                        "socket": "IMUSocket",
                        "Hz": TICKS_PER_SEC,
                        "configuration": {
                            "AccelSigma": 0.00277,
                            "AngVelSigma": 0.00123,
                            "AccelBiasSigma": 0.00141,
                            "AngVelBiasSigma": 0.00388,
                            "ReturnBias": True,
                        },
                    },
                ],
            },
            {
                "agent_name": "auv_observer",
                "agent_type": "HoveringAUV",
                "control_scheme": 0,
                "location": [6.0, 0.0, -8.0],
                "rotation": [0.0, 0.0, 180.0],
                "sensors": [
                    {"sensor_type": "PoseSensor"},
                    {
                        "sensor_type": "RGBCamera",
                        "socket": "CameraLeftSocket",
                        "Hz": CAM_HZ,
                        "configuration": {
                            "CaptureWidth": CAM_SIZE,
                            "CaptureHeight": CAM_SIZE,
                        },
                    },
                    {
                        "sensor_type": "SemanticSegmentationCamera",
                        "socket": "CameraLeftSocket",
                        "Hz": CAM_HZ,
                        "configuration": {
                            "CaptureWidth": CAM_SIZE,
                            "CaptureHeight": CAM_SIZE,
                        },
                    },
                ],
            },
            {
                "agent_name": "uav0",
                "agent_type": "UavAgent",
                "control_scheme": 1,
                "location": [3.0, 0.0, 25.0],
                "sensors": [{"sensor_type": "PoseSensor"}],
            },
        ],
    }


def save_rgb(img: np.ndarray, path: str) -> None:
    a = np.asarray(img)
    Image.fromarray(a[:, :, :3].astype(np.uint8)).save(path)


def save_mask(img: np.ndarray, path: str) -> None:
    a = np.asarray(img)
    if a.ndim == 2:
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(path)
    else:
        Image.fromarray(a[:, :, :3].astype(np.uint8)).save(path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Collaborative tracking data collect")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument(
        "--world",
        default="SimpleUnderwater",
        choices=["SimpleUnderwater", "OpenWater", "PierHarbor", "Dam"],
        help="HoloOcean 世界（Ocean 包）",
    )
    ap.add_argument("--track", default="track_gt", help="序列 track 目录名")
    ap.add_argument(
        "--out",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"),
    )
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        try:
            import holoocean

            print("holoocean OK", getattr(holoocean, "__version__", ""))
        except Exception as e:
            print("holoocean import failed:", e)
            return 1
        return 0

    try:
        import holoocean
    except Exception as e:
        print("需要 holoocean / numpy / pillow:", e)
        return 1

    world = args.world
    scenario = make_scenario(world)
    n_steps = max(1, int(args.seconds * TICKS_PER_SEC))
    settings = Settings(
        world=world,
        package="Ocean",
        ticks_per_sec=TICKS_PER_SEC,
        frames_per_sec=float(CAM_HZ),
        agents=("auv_target", "auv_observer", "uav0"),
        random_seed=0,
        holoocean_version=getattr(holoocean, "__version__", "unknown"),
        notes=f"collab tracking world={world}: target+observer+uav",
    )
    seq_root = os.path.join(args.out, "AirSea-UV")
    print(f"scene={scenario['name']}  world={world}  track={args.track}  steps={n_steps}")
    print(f"out={seq_root}")

    last: dict[tuple[str, str], int] = {}

    def bump(agent: str, key: str, t_ns: int) -> bool:
        k = (agent, key)
        if t_ns > last.get(k, -1):
            last[k] = t_ns
            return True
        return False

    n_pair = 0
    with holoocean.make(scenario_cfg=scenario, show_viewport=not args.headless) as env:
        writers: dict[str, SequenceWriter] = {}
        for agent in ("auv_target", "auv_observer", "uav0"):
            writers[agent] = SequenceWriter(
                root=seq_root, world=world, agent=agent,
                track=args.track, settings=settings,
            )
        try:
            writers["auv_target"].register_pose(
                "pose_groundtruth", rate_hz=float(TICKS_PER_SEC), frame_id="world"
            )
            writers["auv_target"].register_imu(
                "imu0", rate_hz=float(TICKS_PER_SEC), frame_id="auv_target/imu"
            )
            writers["auv_observer"].register_pose(
                "pose_groundtruth", rate_hz=float(TICKS_PER_SEC), frame_id="world"
            )
            writers["auv_observer"].register_camera(
                "rgb", "rgb", rate_hz=float(CAM_HZ), frame_id="auv_observer/cam"
            )
            writers["auv_observer"].register_camera(
                "segmentation", "segmentation", rate_hz=float(CAM_HZ),
                frame_id="auv_observer/cam", notes="observer view masks",
            )
            writers["uav0"].register_pose(
                "pose_groundtruth", rate_hz=float(TICKS_PER_SEC), frame_id="world"
            )

            t0 = time.time()
            for k in range(n_steps):
                # 目标匀速游，观测者稍滞后跟随，UAV 定高
                env.act("auv_target", AUV_FORWARD if k < int(0.85 * n_steps) else AUV_IDLE)
                env.act(
                    "auv_observer",
                    AUV_FORWARD if k < int(0.85 * n_steps) else AUV_IDLE,
                )
                env.act("uav0", np.array([0.0, 0.0, 0.0, UAV_ALTITUDE_CM]))
                state = env.tick()
                t_ns = t_to_ns(state["t"])

                for agent in ("auv_target", "auv_observer", "uav0"):
                    pose = (state.get(agent) or {}).get("PoseSensor")
                    if pose is None or not bump(agent, "pose", t_ns):
                        continue
                    p = pose[:3, 3]
                    q = rot_to_quat_wxyz(pose[:3, :3])
                    writers[agent].add_pose(
                        "pose_groundtruth", t_ns, (p[0], p[1], p[2]), q
                    )

                tpose = (state.get("auv_target") or {}).get("PoseSensor")
                if tpose is not None:
                    imu = (state.get("auv_target") or {}).get("IMUSensor")
                    if imu is not None and bump("auv_target", "imu", t_ns):
                        acc = np.asarray(imu[0], dtype=float).reshape(3)
                        gyr = np.asarray(imu[1], dtype=float).reshape(3)
                        writers["auv_target"].add_imu(
                            "imu0", t_ns,
                            (gyr[0], gyr[1], gyr[2]),
                            (acc[0], acc[1], acc[2]),
                        )

                obs = state.get("auv_observer") or {}
                rgb = obs.get("RGBCamera")
                seg = None
                for key in obs:
                    if "Semantic" in key or "Segmentation" in key:
                        seg = obs[key]
                        break
                if rgb is not None and seg is not None and k % SAVE_EVERY == 0:
                    if bump("auv_observer", "pair", t_ns):
                        fn = f"{t_ns:019d}.png"
                        save_rgb(rgb, writers["auv_observer"].camera_image_path("rgb", fn))
                        writers["auv_observer"].add_camera_frame("rgb", t_ns, fn)
                        save_mask(seg, writers["auv_observer"].camera_image_path("segmentation", fn))
                        writers["auv_observer"].add_camera_frame("segmentation", t_ns, fn)
                        n_pair += 1

                if k % max(1, n_steps // 5) == 0:
                    tp = (state.get("auv_target") or {}).get("PoseSensor")
                    op = (state.get("auv_observer") or {}).get("PoseSensor")
                    tz = tp[:3, 3][2] if tp is not None else float("nan")
                    oz = op[:3, 3][2] if op is not None else float("nan")
                    print(
                        f"  step {k:4d}/{n_steps}  t={state['t']:6.2f}s  "
                        f"target_z={tz:6.2f} obs_z={oz:6.2f} pairs={n_pair}"
                    )

            print(f"  done in {time.time() - t0:.1f}s  pairs={n_pair}")
            for a, w in writers.items():
                print(f"  {a}: {w.stats()}")
            seqs = [
                os.path.join(seq_root, world, a, args.track)
                for a in writers
            ]
        finally:
            for w in writers.values():
                w.close()

    from dataset_norm.validate import main as validate_main

    rc = 0
    for seq in seqs:
        print()
        print("validate:", seq)
        rc = max(rc, validate_main([seq]))
    return rc


if __name__ == "__main__":
    sys.exit(main())
