"""声学中继两跳：AUV → USV → UAV

对应跨介质通信中的「经水面中继」：
  第 1 跳 AUV→USV（水声），第 2 跳 USV→UAV（同为 AcousticBeacon 近似）。
观测按 hop 写入 acoustic_beacon/data.csv。

依赖：holoocean、numpy

用法（仓库根目录）：
    python examples/collect_acoustic_relay.py --headless --seconds 6

产物：
    examples/out/AirSea-UV/SimpleUnderwater/
        uav0/track_relay/pose_groundtruth/
        sv0/track_relay/pose_groundtruth/
        auv0/track_relay/pose_groundtruth/
        sv0/track_relay/acoustic_beacon/   # 中继节点观测（若写在 sv）
        auv0/track_relay/acoustic_beacon/  # 第1跳
        实际：第1跳记 auv0，第2跳记 uav0 或 sv0 —— 见下文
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
    from ._common import AUV_FORWARD, AUV_IDLE, rot_to_quat_wxyz, t_to_ns
except ImportError:
    from _common import AUV_FORWARD, AUV_IDLE, rot_to_quat_wxyz, t_to_ns

WORLD = "SimpleUnderwater"
TICKS_PER_SEC = 30
UAV_ALTITUDE_CM = 2500.0
PING_EVERY_SEC = 2.0
PING_EVERY_TICKS = int(PING_EVERY_SEC * TICKS_PER_SEC)
RELAY_DELAY_TICKS = 4  # 收到后稍候再转发，避开 sending_to 记账问题
BEACON_MAX_DIST = 500.0
ID_UAV, ID_SV, ID_AUV = 0, 2, 1

SCENARIO = {
    "name": "collect_acoustic_relay",
    "world": WORLD,
    "package_name": "Ocean",
    "main_agent": "auv0",
    "ticks_per_sec": TICKS_PER_SEC,
    "agents": [
        {
            "agent_name": "auv0",
            "agent_type": "HoveringAUV",
            "control_scheme": 0,
            "location": [0.0, 0.0, -10.0],
            "sensors": [
                {"sensor_type": "PoseSensor"},
                {
                    "sensor_type": "AcousticBeaconSensor",
                    "configuration": {"id": ID_AUV, "MaxDistance": BEACON_MAX_DIST},
                },
            ],
        },
        {
            "agent_name": "sv0",
            "agent_type": "SurfaceVessel",
            "control_scheme": 0,
            "location": [30.0, 0.0, 0.0],
            "sensors": [
                {"sensor_type": "PoseSensor"},
                {
                    "sensor_type": "AcousticBeaconSensor",
                    "configuration": {"id": ID_SV, "MaxDistance": BEACON_MAX_DIST},
                },
            ],
        },
        {
            "agent_name": "uav0",
            "agent_type": "UavAgent",
            "control_scheme": 1,
            "location": [30.0, 20.0, 40.0],
            "sensors": [
                {"sensor_type": "PoseSensor"},
                {
                    "sensor_type": "AcousticBeaconSensor",
                    "configuration": {"id": ID_UAV, "MaxDistance": BEACON_MAX_DIST},
                },
            ],
        },
    ],
}

ACOUSTIC_HEADER = [
    "#timestamp [ns]",
    "hop",  # 1 = auv->sv, 2 = sv->uav
    "link",  # auv_sv / sv_uav
    "medium",
    "r [m]",
    "phi [rad]",
    "theta [rad]",
    "src_x [m]",
    "src_y [m]",
    "src_z [m]",
    "rx_x [m]",
    "rx_y [m]",
    "rx_z [m]",
]


def write_meta(sensor_dir: str, rate_hz: float) -> str:
    os.makedirs(sensor_dir, exist_ok=True)
    with open(os.path.join(sensor_dir, "sensor.yaml"), "w", encoding="utf-8") as f:
        f.write(
            "sensor_type: acoustic_beacon\n"
            f"rate_hz: {rate_hz:g}\n"
            "frame_id: relay/acoustic\n"
            "topic: acoustic_beacon\n"
        )
    csv_path = os.path.join(sensor_dir, "data.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(ACOUSTIC_HEADER)
    return csv_path


def collect(out_root: str, seconds: float, show: bool, warmup: int) -> list[str]:
    import holoocean
    from holoocean.sensors import AcousticBeaconSensor

    n_steps = max(1, int(seconds * TICKS_PER_SEC))
    settings = Settings(
        world=WORLD,
        package="Ocean",
        ticks_per_sec=TICKS_PER_SEC,
        frames_per_sec=1.0 / PING_EVERY_SEC,
        agents=("uav0", "sv0", "auv0"),
        random_seed=0,
        holoocean_version=getattr(holoocean, "__version__", "unknown"),
        notes="acoustic relay hop1 auv->sv hop2 sv->uav",
    )
    seq_root = os.path.join(out_root, "AirSea-UV")

    n_stale = len(AcousticBeaconSensor.instances)
    AcousticBeaconSensor.instances = dict()
    if n_stale:
        print(f"  [清理] 清掉 {n_stale} 个残留 acoustic beacon 实例")

    print(f"scene={SCENARIO['name']}  steps={n_steps}  out={seq_root}")
    last: dict[tuple[str, str], int] = {}

    def bump(key: tuple[str, str], t_ns: int) -> bool:
        if t_ns > last.get(key, -1):
            last[key] = t_ns
            return True
        return False

    # hop1：AUV 发起，观测记在 auv0（发起方收 RESPu）
    # hop2：USV 发起，观测记在 sv0
    hop1_csv = write_meta(
        os.path.join(seq_root, WORLD, "auv0", "track_relay", "acoustic_beacon"),
        1.0 / PING_EVERY_SEC,
    )
    hop2_csv = write_meta(
        os.path.join(seq_root, WORLD, "sv0", "track_relay", "acoustic_beacon"),
        1.0 / PING_EVERY_SEC,
    )

    n_p1 = n_p2 = n_sent1 = n_sent2 = 0
    # 待转发队列：sv 收到 hop1 后 delay 步再发给 uav
    pending_relay: list[int] = []
    poses = {n: np.zeros(3) for n in ("auv0", "sv0", "uav0")}
    seqs: list[str] = []
    writers: dict[str, SequenceWriter] = {}

    with holoocean.make(scenario_cfg=SCENARIO, show_viewport=show) as env:
        for name in ("auv0", "sv0", "uav0"):
            writers[name] = SequenceWriter(
                root=seq_root, world=WORLD, agent=name,
                track="track_relay", settings=settings,
            )
        try:
            for name in writers:
                writers[name].register_pose(
                    "pose_groundtruth", rate_hz=float(TICKS_PER_SEC), frame_id="world"
                )

            for _ in range(warmup):
                env.act("uav0", np.array([0.0, 0.0, 0.0, UAV_ALTITUDE_CM]))
                env.act("sv0", np.zeros(2))
                env.act("auv0", AUV_IDLE)
                env.tick()

            t0 = time.time()
            for k in range(n_steps):
                # hop1：AUV → USV
                if k % PING_EVERY_TICKS == 0:
                    env.send_acoustic_message(ID_AUV, ID_SV, "MSG_REQU", "r1")
                    n_sent1 += 1

                # 待转发的 hop2
                while pending_relay and pending_relay[0] <= k:
                    pending_relay.pop(0)
                    env.send_acoustic_message(ID_SV, ID_UAV, "MSG_REQU", "r2")
                    n_sent2 += 1

                env.act("uav0", np.array([0.0, 0.0, 0.0, UAV_ALTITUDE_CM]))
                env.act("sv0", np.zeros(2))
                env.act(
                    "auv0",
                    AUV_FORWARD if k < int(0.8 * n_steps) else AUV_IDLE,
                )
                state = env.tick()
                t_ns = t_to_ns(state["t"])

                for name in writers:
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

                # hop1 到达：AUV 发起并收到对 SV 的回复
                auv_b = (state.get("auv0") or {}).get("AcousticBeaconSensor")
                if auv_b is not None and len(auv_b) >= 6:
                    if bump(("auv0", "hop1"), t_ns):
                        _kind, src, _payload, phi, theta, r = auv_b[:6]
                        src_p = poses["sv0"]  # 回复方为 SV
                        rx = poses["auv0"]
                        with open(hop1_csv, "a", newline="", encoding="utf-8") as f:
                            csv.writer(f).writerow(
                                [
                                    t_ns, 1, "auv_sv", "water",
                                    float(r), float(phi), float(theta),
                                    src_p[0], src_p[1], src_p[2],
                                    rx[0], rx[1], rx[2],
                                ]
                            )
                        n_p1 += 1
                        pending_relay.append(k + RELAY_DELAY_TICKS)

                # hop2 到达：USV 发起 ping UAV 并收到回复
                sv_b = (state.get("sv0") or {}).get("AcousticBeaconSensor")
                if sv_b is not None and len(sv_b) >= 6:
                    if bump(("sv0", "hop2"), t_ns):
                        _kind, src, _payload, phi, theta, r = sv_b[:6]
                        src_p = poses["uav0"]
                        rx = poses["sv0"]
                        with open(hop2_csv, "a", newline="", encoding="utf-8") as f:
                            csv.writer(f).writerow(
                                [
                                    t_ns, 2, "sv_uav", "water",
                                    float(r), float(phi), float(theta),
                                    src_p[0], src_p[1], src_p[2],
                                    rx[0], rx[1], rx[2],
                                ]
                            )
                        n_p2 += 1

                if k % max(1, n_steps // 5) == 0:
                    print(
                        f"  step {k:4d}/{n_steps}  t={state['t']:6.2f}s  "
                        f"hop1 {n_sent1}/{n_p1}  hop2 {n_sent2}/{n_p2}"
                    )

            print(
                f"  done in {time.time() - t0:.1f}s  "
                f"sent1={n_sent1} recv1={n_p1}  sent2={n_sent2} recv2={n_p2}"
            )
            for name, w in writers.items():
                print(f"  {name}: {w.stats()}")
                seqs.append(os.path.join(seq_root, WORLD, name, "track_relay"))
        finally:
            for w in writers.values():
                w.close()

    return seqs


def main() -> int:
    ap = argparse.ArgumentParser(description="Acoustic relay AUV->USV->UAV")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--warmup", type=int, default=40)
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
