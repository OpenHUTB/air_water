"""空–水光学链路采集：USV → UAV（OpticalModem）

对应跨介质通信中的空–水界面链路。实测配置：
- SurfaceVessel @ [0,0,0] yaw=0，默认光 socket
- UavAgent @ [4,0,1] yaw=180°，OpticalModem 挂 SonarSocket
- MaxDistance=25 m，LaserAngle=80°，高度指令 100 cm
- 方向以 sv→uav 为准（本配置下稳定收到）

消息到达时写入 optical_modem/data.csv（link、medium=air）。

依赖：holoocean、numpy

用法（仓库根目录）：
    python examples/collect_airwater_optical.py --headless --seconds 4

产物：
    examples/out/AirSea-UV/SimpleUnderwater/
        uav0/track_opt/pose_groundtruth/
        sv0/track_opt/{pose_groundtruth/, optical_modem/}
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from dataset_norm import SequenceWriter, Settings  # noqa: E402

try:
    from ._common import rot_to_quat_wxyz, t_to_ns
except ImportError:
    from _common import rot_to_quat_wxyz, t_to_ns

WORLD = "SimpleUnderwater"
TICKS_PER_SEC = 30
UAV_ALTITUDE_CM = 100.0
SEND_EVERY_SEC = 1.0
SEND_EVERY_TICKS = int(SEND_EVERY_SEC * TICKS_PER_SEC)
ID_SV, ID_UAV = 0, 1
MAX_DIST = 25.0
LASER_ANGLE = 80.0

SCENARIO = {
    "name": "collect_airwater_optical",
    "world": WORLD,
    "package_name": "Ocean",
    "main_agent": "sv0",
    "ticks_per_sec": TICKS_PER_SEC,
    "agents": [
        {
            "agent_name": "sv0",
            "agent_type": "SurfaceVessel",
            "control_scheme": 0,
            "location": [0.0, 0.0, 0.0],
            "rotation": [0.0, 0.0, 0.0],
            "sensors": [
                {"sensor_type": "PoseSensor"},
                {
                    "sensor_type": "OpticalModemSensor",
                    "configuration": {
                        "id": ID_SV,
                        "MaxDistance": MAX_DIST,
                        "LaserAngle": LASER_ANGLE,
                    },
                },
            ],
        },
        {
            "agent_name": "uav0",
            "agent_type": "UavAgent",
            "control_scheme": 1,
            "location": [4.0, 0.0, 1.0],
            "rotation": [0.0, 0.0, 180.0],
            "sensors": [
                {"sensor_type": "PoseSensor"},
                {
                    "sensor_type": "OpticalModemSensor",
                    "socket": "SonarSocket",
                    "configuration": {
                        "id": ID_UAV,
                        "MaxDistance": MAX_DIST,
                        "LaserAngle": LASER_ANGLE,
                    },
                },
            ],
        },
    ],
}

OPT_HEADER = [
    "#timestamp [ns]",
    "link",  # sv_uav
    "medium",  # air
    "payload",
    "tx_x [m]",
    "tx_y [m]",
    "tx_z [m]",
    "rx_x [m]",
    "rx_y [m]",
    "rx_z [m]",
]


def write_opt_meta(sensor_dir: str) -> str:
    os.makedirs(sensor_dir, exist_ok=True)
    with open(os.path.join(sensor_dir, "sensor.yaml"), "w", encoding="utf-8") as f:
        f.write(
            "sensor_type: optical_modem\n"
            f"rate_hz: {1.0 / SEND_EVERY_SEC:.6g}\n"
            "frame_id: uav0/optical\n"
            "topic: optical_modem\n"
            'notes: "air-surface optical, link=sv_uav"\n'
        )
    csv_path = os.path.join(sensor_dir, "data.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(OPT_HEADER)
    return csv_path


def collect(out_root: str, seconds: float, show: bool, warmup: int) -> list[str]:
    import holoocean
    from holoocean.sensors import OpticalModemSensor

    n_steps = max(1, int(seconds * TICKS_PER_SEC))
    settings = Settings(
        world=WORLD,
        package="Ocean",
        ticks_per_sec=TICKS_PER_SEC,
        frames_per_sec=1.0 / SEND_EVERY_SEC,
        agents=("uav0", "sv0"),
        random_seed=0,
        holoocean_version=getattr(holoocean, "__version__", "unknown"),
        notes="air-surface optical modem sv->uav",
    )
    seq_root = os.path.join(out_root, "AirSea-UV")

    n_stale = len(getattr(OpticalModemSensor, "instances", {}) or {})
    OpticalModemSensor.instances = dict()
    if n_stale:
        print(f"  [清理] 清掉 {n_stale} 个残留 optical modem 实例")

    print(f"scene={SCENARIO['name']}  steps={n_steps}  out={seq_root}")
    last: dict[tuple[str, str], int] = {}

    def bump(key: tuple[str, str], t_ns: int) -> bool:
        if t_ns > last.get(key, -1):
            last[key] = t_ns
            return True
        return False

    opt_csv = write_opt_meta(
        os.path.join(seq_root, WORLD, "uav0", "track_opt", "optical_modem")
    )
    n_sent = n_recv = 0
    poses = {"uav0": np.zeros(3), "sv0": np.zeros(3)}
    seqs: list[str] = []
    writers: dict[str, SequenceWriter] = {}

    with holoocean.make(scenario_cfg=SCENARIO, show_viewport=show) as env:
        for name in ("uav0", "sv0"):
            writers[name] = SequenceWriter(
                root=seq_root, world=WORLD, agent=name,
                track="track_opt", settings=settings,
            )
        try:
            for name in writers:
                writers[name].register_pose(
                    "pose_groundtruth", rate_hz=float(TICKS_PER_SEC), frame_id="world"
                )

            for _ in range(warmup):
                env.act("uav0", np.array([0.0, 0.0, 0.0, UAV_ALTITUDE_CM]))
                env.act("sv0", np.zeros(2))
                env.tick()

            t0 = time.time()
            for k in range(n_steps):
                # 每秒：水面船 → 无人机（空-水光链路）
                if k % SEND_EVERY_TICKS == 0:
                    env.send_optical_message(ID_SV, ID_UAV, "sv_hello")
                    n_sent += 1

                env.act("uav0", np.array([0.0, 0.0, 0.0, UAV_ALTITUDE_CM]))
                env.act("sv0", np.zeros(2))
                state = env.tick()
                t_ns = t_to_ns(state["t"])

                for name in ("uav0", "sv0"):
                    pose = (state.get(name) or {}).get("PoseSensor")
                    if pose is None:
                        continue
                    p = pose[:3, 3]
                    poses[name] = p.copy()
                    q = rot_to_quat_wxyz(pose[:3, :3])
                    if bump((name, "pose"), t_ns):
                        writers[name].add_pose(
                            "pose_groundtruth", t_ns, (p[0], p[1], p[2]), q
                        )

                msg = (state.get("uav0") or {}).get("OpticalModemSensor")
                if msg is not None and bump(("uav0", "opt"), t_ns):
                    n_recv += 1
                    tx, rx = poses["sv0"], poses["uav0"]
                    with open(opt_csv, "a", newline="", encoding="utf-8") as f:
                        csv.writer(f).writerow(
                            [
                                t_ns,
                                "sv_uav",
                                "air",
                                str(msg),
                                tx[0],
                                tx[1],
                                tx[2],
                                rx[0],
                                rx[1],
                                rx[2],
                            ]
                        )

                if k % max(1, n_steps // 5) == 0:
                    print(
                        f"  step {k:4d}/{n_steps}  t={state['t']:6.2f}s  "
                        f"uav_z={poses['uav0'][2]:6.2f}  "
                        f"opt sent={n_sent} recv={n_recv}"
                    )

            print(f"  done in {time.time() - t0:.1f}s  sent={n_sent} recv={n_recv}")
            for name, w in writers.items():
                print(f"  {name}: {w.stats()}")
                seqs.append(os.path.join(seq_root, WORLD, name, "track_opt"))
        finally:
            for w in writers.values():
                w.close()

    return seqs


def main() -> int:
    ap = argparse.ArgumentParser(description="USV->UAV optical air-water collect")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--warmup", type=int, default=30)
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
        import holoocean  # noqa: F401
    except Exception as e:
        print("需要 holoocean 与 numpy:", e)
        return 1

    seqs = collect(
        args.out, seconds=args.seconds, show=not args.headless, warmup=args.warmup
    )
    from dataset_norm.validate import main as validate_main

    rc = 0
    for seq in seqs:
        print()
        print("validate:", seq)
        rc = max(rc, validate_main([seq]))
    return rc


if __name__ == "__main__":
    sys.exit(main())
