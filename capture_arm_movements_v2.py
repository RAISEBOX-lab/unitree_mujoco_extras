#!/usr/bin/env python3
"""
capture_arm_movements.py

Subscribe to "rt/lowstate", log 10 arm joints at ~5 Hz into a CSV,
and print them to the console. Stop with Ctrl+C.

Usage:
  python3 capture_arm_movements.py --iface eth0 --outfile arm_record.csv
"""

import argparse
import csv
import signal
import sys
import threading
import time
from math import isnan

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_  # G1/H1-2

# DDS topic
TOPIC_STATE = "rt/lowstate"

# Joint indices (must match your C++ enum)
class JointIndex:
    LeftHipPitch = 0
    LeftHipRoll = 1
    LeftHipYaw = 2
    LeftKnee = 3
    LeftAnkle = 4
    LeftAnkleRoll = 5
    RightHipPitch = 6
    RightHipRoll = 7
    RightHipYaw = 8
    RightKnee = 9
    RightAnkle = 10
    RightAnkleRoll = 11
    WaistYaw = 12
    WaistRoll = 13
    WaistPitch = 14
    LeftShoulderPitch = 15
    LeftShoulderRoll = 16
    LeftShoulderYaw = 17
    LeftElbowPitch = 18
    LeftElbowRoll = 19
    LeftWristPitch = 20
    LeftWristYaw = 21
    RightShoulderPitch = 22
    RightShoulderRoll = 23
    RightShoulderYaw = 24
    RightElbowPitch = 25
    RightElbowRoll = 26
    RightWristPitch = 27
    RightWristYaw = 28
    NotUsedJoint = 29


JOINT_NAMES = [
    "LeftShoulderPitch",
    "LeftShoulderRoll",
    "LeftShoulderYaw",
    "LeftElbowPitch",
    "LeftElbowRoll",
    "RightShoulderPitch",
    "RightShoulderRoll",
    "RightShoulderYaw",
    "RightElbowPitch",
    "RightElbowRoll",
]

ARM_JOINTS = [
    JointIndex.LeftShoulderPitch,
    JointIndex.LeftShoulderRoll,
    JointIndex.LeftShoulderYaw,
    JointIndex.LeftElbowPitch,
    JointIndex.LeftElbowRoll,
    JointIndex.RightShoulderPitch,
    JointIndex.RightShoulderRoll,
    JointIndex.RightShoulderYaw,
    JointIndex.RightElbowPitch,
    JointIndex.RightElbowRoll,
]

# Shared state between DDS callback and main loop
_running = True
_state_lock = threading.Lock()
_last_state = None  # type: LowState_ | None


def sigint_handler(signum, frame):
    global _running
    _running = False


def lowstate_handler(msg: LowState_):
    """
    DDS callback: store the latest LowState_ snapshot.
    """
    global _last_state
    with _state_lock:
        _last_state = msg


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture G1 arm joint positions from rt/lowstate."
    )
    parser.add_argument(
        "--iface",
        default="eth0",
        help="Network interface connected to the robot (default: eth0)",
    )
    parser.add_argument(
        "--outfile",
        default="arm_record.csv",
        help="Output CSV file (default: arm_record.csv)",
    )
    parser.add_argument(
        "--rate",
        type=float,
        default=5.0,
        help="Logging rate in Hz (default: 5.0)",
    )
    parser.add_argument(
        "--domain",
        type=int,
        default=1,
        help="DDS domain ID (default: 1)",
    )
    return parser.parse_args()


def main():
    global _running

    args = parse_args()

    signal.signal(signal.SIGINT, sigint_handler)

    print(
        f"[INFO] iface={args.iface} outfile={args.outfile} rate={args.rate:.1f} Hz domain={args.domain}",
        flush=True,
    )

    # Init DDS
    # Same procedure as other scripts:
    #   - No CLI args at all -> ChannelFactoryInitialize()
    #   - With any args      -> ChannelFactoryInitialize(domain, iface)
    if len(sys.argv) == 1:
        ChannelFactoryInitialize()
    else:
        ChannelFactoryInitialize(args.domain, args.iface)

    # Subscribe to rt/lowstate
    sub = ChannelSubscriber(TOPIC_STATE, LowState_)
    # queue depth = 10 (like C++ InitChannel(..., 1) but a bit more relaxed)
    sub.Init(lowstate_handler, 10)

    print(f"[INFO] Subscribed to '{TOPIC_STATE}'. Recording… (Ctrl+C to stop)", flush=True)

    # Open CSV
    try:
        csv_file = open(args.outfile, "w", newline="", encoding="utf-8")
    except OSError as e:
        print(f"[ERR] cannot open '{args.outfile}': {e}", file=sys.stderr)
        sys.exit(1)

    writer = csv.writer(csv_file)
    # Header
    writer.writerow(["t_sec"] + JOINT_NAMES)
    csv_file.flush()

    t0 = time.monotonic()
    period = 1.0 / args.rate if args.rate > 0.0 else 0.0
    sample_count = 0

    try:
        while _running:
            loop_start = time.monotonic()

            # Take snapshot of latest lowstate
            with _state_lock:
                snapshot = _last_state

            if snapshot is None:
                print("[INFO] waiting for first lowstate...", flush=True)
            else:
                motors = snapshot.motor_state
                n_motors = len(motors)

                # Extract arm joint positions
                qs = []
                for idx in ARM_JOINTS:
                    if idx < n_motors:
                        # For hg messages, q is a plain attribute
                        qs.append(float(motors[idx].q))
                    else:
                        qs.append(float("nan"))

                t_sec = loop_start - t0

                # Write CSV (fixed 6 decimals like C++ std::setprecision(6))
                row = ["{:.6f}".format(t_sec)] + [
                    "{:.6f}".format(v) if not isnan(v) else "nan" for v in qs
                ]
                writer.writerow(row)

                sample_count += 1
                # Flush occasionally
                if sample_count % int(max(1, args.rate * 5.0)) == 0:
                    csv_file.flush()

                # Print to console (3 decimals like the C++ std::setprecision(3))
                joints_str = ", ".join(
                    f"{name}:{val:.3f}"
                    for name, val in zip(JOINT_NAMES, qs)
                )
                print(f"[t={t_sec:.3f}s] {joints_str}", flush=True)

            if period > 0.0:
                elapsed = time.monotonic() - loop_start
                sleep_time = period - elapsed
                if sleep_time > 0.0:
                    time.sleep(sleep_time)

    finally:
        csv_file.flush()
        csv_file.close()
        print(f"[INFO] Saved {sample_count} samples to {args.outfile}")


if __name__ == "__main__":
    main()
