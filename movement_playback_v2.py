#!/usr/bin/env python3
# movement_playback.py — smooth CSV playback for Unitree G1 arms + constant WaistYaw

import argparse
import csv
import signal
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.core.channel import ChannelPublisher
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, MotorCmd_

TOPIC_ARM_SDK = "rt/arm_sdk"

# ----------------- Joint indices (match your C++ enum) -----------------
kWaistYaw           = 12  # we will command this at a constant value
kLeftShoulderPitch  = 15
kLeftShoulderRoll   = 16
kLeftShoulderYaw    = 17
kLeftElbowPitch     = 18
kLeftElbowRoll      = 19
kRightShoulderPitch = 22
kRightShoulderRoll  = 23
kRightShoulderYaw   = 24
kRightElbowPitch    = 25
kRightElbowRoll     = 26

# Old convention used 29 as the "enable/weight" slot; in your IDL the array length is 35.
# We'll use index 29 if available, else the last valid index.
MOTOR_SIZE   = 35                 # from generated IDL (_LowCmd_.py): motor_cmd: array[..., 35]
ENABLE_INDEX = 29 if MOTOR_SIZE > 29 else MOTOR_SIZE - 1

# Only the 10 arm joints come from CSV:
ARM_JOINTS = [
    kLeftShoulderPitch, kLeftShoulderRoll, kLeftShoulderYaw,
    kLeftElbowPitch,    kLeftElbowRoll,
    kRightShoulderPitch,kRightShoulderRoll,kRightShoulderYaw,
    kRightElbowPitch,   kRightElbowRoll,
]

# CSV column names for those 10 arm joints:
JOINT_NAMES = [
    "LeftShoulderPitch","LeftShoulderRoll","LeftShoulderYaw","LeftElbowPitch","LeftElbowRoll",
    "RightShoulderPitch","RightShoulderRoll","RightShoulderYaw","RightElbowPitch","RightElbowRoll"
]

# ----------------- Data structures -----------------

@dataclass
class Sample:
    t: float                # seconds
    q: List[float]          # 10 joint values (rad)

# ----------------- Helpers for LowCmd_ message (IDL quirks safe) -----------------

def _motor_cmd_accessor(msg: LowCmd_, idx: int):
    """
    Some IDL bindings expose: msg.motor_cmd().at(i).q(value)
    Others expose arrays/attrs: msg.motor_cmd[i].q = value
    This returns a proxy with .set(q=?, dq=?, kp=?, kd=?, tau=?)
    """
    mm = None
    try:
        mm = msg.motor_cmd().at(idx)
        style = "method"
    except Exception:
        try:
            mm = msg.motor_cmd[idx]
            style = "attr"
        except Exception as e:
            raise RuntimeError(f"Cannot access motor_cmd at index {idx}: {e}")

    class Proxy:
        def __init__(self, node, style):
            self.n = node
            self.style = style

        def set(self, q=None, dq=None, kp=None, kd=None, tau=None):
            if self.style == "method":
                if q  is not None: self.n.q(q)
                if dq is not None: self.n.dq(dq)
                if kp is not None: self.n.kp(kp)
                if kd is not None: self.n.kd(kd)
                if tau is not None: self.n.tau(tau)
            else:
                if q  is not None: setattr(self.n, "q",  q)
                if dq is not None: setattr(self.n, "dq", dq)
                if kp is not None: setattr(self.n, "kp", kp)
                if kd is not None: setattr(self.n, "kd", kd)
                if tau is not None: setattr(self.n, "tau", tau)

    return Proxy(mm, style)

def make_motor_cmd() -> MotorCmd_:
    """Create a MotorCmd_ with zeroed fields (supports ctor variants)."""
    try:
        return MotorCmd_(mode=0, q=0.0, dq=0.0, tau=0.0, kp=0.0, kd=0.0, reserve=0)
    except TypeError:
        mc = MotorCmd_()
        mc.mode = 0
        mc.q = 0.0
        mc.dq = 0.0
        mc.tau = 0.0
        mc.kp = 0.0
        mc.kd = 0.0
        mc.reserve = 0
        return mc

def make_lowcmd() -> LowCmd_:
    """Create a LowCmd_ with the correct array sizes for motor_cmd[35] and reserve[4]."""
    motor_cmd = [make_motor_cmd() for _ in range(MOTOR_SIZE)]
    reserve4  = [0, 0, 0, 0]
    try:
        return LowCmd_(mode_pr=0, mode_machine=0, motor_cmd=motor_cmd, reserve=reserve4, crc=0)
    except TypeError:
        msg = LowCmd_()
        msg.mode_pr = 0
        msg.mode_machine = 0
        msg.motor_cmd = motor_cmd
        msg.reserve = reserve4
        msg.crc = 0
        return msg

def send_weight(pub: ChannelPublisher, kp: float, kd: float, weight: float, waist_yaw: float):
    """Weight ramp step; also set constant WaistYaw."""
    msg = make_lowcmd()
    _motor_cmd_accessor(msg, ENABLE_INDEX).set(q=float(weight))
    # Apply gains to arm joints
    for j in ARM_JOINTS:
        if j >= MOTOR_SIZE:
            continue
        _motor_cmd_accessor(msg, j).set(dq=0.0, kp=float(kp), kd=float(kd), tau=0.0)
    # Command constant WaistYaw (q) with same gains; keep velocity 0
    if kWaistYaw < MOTOR_SIZE:
        _motor_cmd_accessor(msg, kWaistYaw).set(q=float(waist_yaw), dq=0.0, kp=float(kp), kd=float(kd), tau=0.0)
    pub.Write(msg, timeout=0.5)

def ramp_weight(pub: ChannelPublisher, kp: float, kd: float, seconds: float, up: bool, waist_yaw: float):
    steps = max(1, int(round(seconds / 0.02)))
    for i in range(steps):
        w = (i + 1) / steps if up else 1.0 - (i + 1) / steps
        send_weight(pub, kp, kd, w, waist_yaw)
        time.sleep(0.02)

# ----------------- CSV loading -----------------

def load_csv(path: Path) -> List[Sample]:
    if not path.exists():
        print(f"[ERR] CSV not found: {path}", file=sys.stderr)
        sys.exit(1)

    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            print("[ERR] Empty CSV", file=sys.stderr)
            sys.exit(1)

        header = [h.strip() for h in header]
        def find(col: str) -> int:
            return header.index(col) if col in header else -1

        i_t = find("t_sec")
        if i_t < 0:
            print("[ERR] Missing column 't_sec'", file=sys.stderr)
            sys.exit(1)

        idx = []
        for name in JOINT_NAMES:
            j = find(name)
            if j < 0:
                print(f"[ERR] Missing joint column '{name}'", file=sys.stderr)
                sys.exit(1)
            idx.append(j)

        seq: List[Sample] = []
        for row in reader:
            if not row or (len(row) <= i_t):
                continue
            try:
                t = float(row[i_t])
            except Exception:
                continue
            q = []
            for j in idx:
                try:
                    q.append(float(row[j]))
                except Exception:
                    q.append(float("nan"))
            seq.append(Sample(t=t, q=q))

    if not seq:
        print("[ERR] No data rows in CSV", file=sys.stderr)
        sys.exit(1)

    # Ensure non-decreasing time
    prev = -1e9
    for s in seq:
        if s.t < prev:
            s.t = prev
        prev = s.t

    return seq

# ----------------- Interpolation + scheduling -----------------

def clamp(x, a, b):
    return a if x < a else (b if x > b else x)

def find_segment(seq: List[Sample], t: float) -> int:
    """Find k s.t. seq[k].t <= t <= seq[k+1].t (binary search)."""
    lo, hi = 0, len(seq) - 2
    if t <= seq[0].t:
        return 0
    if t >= seq[-1].t:
        return hi
    while lo <= hi:
        mid = (lo + hi) // 2
        if seq[mid].t <= t <= seq[mid + 1].t:
            return mid
        if t < seq[mid].t:
            hi = mid - 1
        else:
            lo = mid + 1
    return max(0, min(len(seq) - 2, lo))

# ----------------- Main playback -----------------

def main():
    ap = argparse.ArgumentParser(description="Smooth CSV arm playback (Unitree G1) + constant WaistYaw")
    ap.add_argument("--iface", default="eth0", help="Network interface (default: eth0)")
    ap.add_argument("--csv",   default="arm_record.csv", help="CSV path")
    ap.add_argument("--speed", type=float, default=1.0, help="Playback speed factor (>0)")
    ap.add_argument("--ctrl_hz", type=int, default=100, help="Control rate Hz (>=10)")
    ap.add_argument("--kp", type=float, default=35.0, help="Position gain")
    ap.add_argument("--kd", type=float, default=4.0,  help="Damping gain")
    ap.add_argument("--weight_ramp_s", type=float, default=1.0, help="Weight ramp seconds up/down")
    ap.add_argument("--smoothing", type=float, default=0.0, help="EMA smoothing on q (0..1)")
    ap.add_argument("--waist_yaw", type=float, default=0.0, help="Constant WaistYaw angle (radians)")
    ap.add_argument("--domain", type=int, default=1, help="DDS domain ID (default: 1)")
    args = ap.parse_args()

    if args.ctrl_hz < 10:
        args.ctrl_hz = 10
    if args.speed <= 0.0:
        args.speed = 1.0
    a = clamp(args.smoothing, 0.0, 1.0)

    seq = load_csv(Path(args.csv))
    t0, tN = seq[0].t, seq[-1].t
    duration = tN - t0
    total_play = duration / args.speed
    print(f"[INFO] CSV duration: {duration:.2f} s | ctrl_hz={args.ctrl_hz} | kp={args.kp:.1f} kd={args.kd:.1f} "
          f"| speed={args.speed:.2f} | smoothing={a:.3f}")
    print(f"[INFO] IDL motor_cmd size: {MOTOR_SIZE} | enable index: {ENABLE_INDEX} | waist_yaw={args.waist_yaw:.3f} rad")

    # DDS init + publisher
    # Same procedure:
    #   - No CLI args  -> ChannelFactoryInitialize()
    #   - With args    -> ChannelFactoryInitialize(domain, iface)
    if len(sys.argv) == 1:
        print("[DDS] Using default DDS init (ChannelFactoryInitialize()).")
        ChannelFactoryInitialize()
    else:
        print(f"[DDS] DOMAIN_ID={args.domain} INTERFACE={args.iface}")
        ChannelFactoryInitialize(args.domain, args.iface)

    pub = ChannelPublisher(TOPIC_ARM_SDK, LowCmd_)
    pub.Init()  # no args

    # SIGINT handling
    running = True
    def on_sigint(sig, frame):
        nonlocal running
        running = False
        print("\n[INTERRUPT] Stopping …")
    signal.signal(signal.SIGINT, on_sigint)

    # Ramp up (includes constant WaistYaw)
    print("[INFO] Ramping weight up…")
    ramp_weight(pub, args.kp, args.kd, args.weight_ramp_s, up=True, waist_yaw=args.waist_yaw)

    # Control loop
    dt = 1.0 / args.ctrl_hz
    start = time.perf_counter()
    next_deadline = start

    q_prev = [0.0]*10
    have_prev = False

    tick = 0
    while running:
        t_play = tick * dt
        if t_play > total_play:
            break

        # Map playback time to original time
        t_orig = t0 + t_play * args.speed

        # Interpolate q(t_orig)
        k = find_segment(seq, t_orig)
        s0, s1 = seq[k], seq[k+1]
        denom = (s1.t - s0.t)
        alpha = clamp((t_orig - s0.t) / denom, 0.0, 1.0) if denom > 0.0 else 0.0

        q = [(1.0 - alpha) * s0.q[j] + alpha * s1.q[j] for j in range(10)]

        # EMA smoothing
        if a > 0.0 and have_prev:
            q = [a*q[j] + (1.0 - a)*q_prev[j] for j in range(10)]

        # Velocity feed-forward
        if have_prev:
            dq = [(q[j] - q_prev[j]) / dt for j in range(10)]
        else:
            dq = [0.0]*10
            have_prev = True
        q_prev = q[:]

        # Build & publish LowCmd_
        msg = make_lowcmd()
        _motor_cmd_accessor(msg, ENABLE_INDEX).set(q=1.0)  # keep enabled

        # Command arms from CSV
        for j_idx, joint_enum in enumerate(ARM_JOINTS):
            if joint_enum >= MOTOR_SIZE:
                continue
            _motor_cmd_accessor(msg, joint_enum).set(
                q=float(q[j_idx]),
                dq=float(dq[j_idx]),
                kp=float(args.kp),
                kd=float(args.kd),
                tau=0.0
            )

        # Command constant WaistYaw
        if kWaistYaw < MOTOR_SIZE:
            _motor_cmd_accessor(msg, kWaistYaw).set(
                q=float(args.waist_yaw),
                dq=0.0,
                kp=float(args.kp),
                kd=float(args.kd),
                tau=0.0
            )

        pub.Write(msg, timeout=0.5)

        # sleep-until to maintain rate
        tick += 1
        next_deadline += dt
        now = time.perf_counter()
        sleep_s = next_deadline - now
        if sleep_s > 0:
            time.sleep(sleep_s)
        else:
            # We're late; realign next_deadline to now to avoid drift explosion
            next_deadline = time.perf_counter()

        # progress line ~2 Hz
        if (tick % max(1, args.ctrl_hz // 2)) == 0:
            wall = time.perf_counter() - start
            print(f"[PLAY] {wall:.2f} / {total_play:.2f} s", end="\r", flush=True)

    print("\n[INFO] Ramping weight down…")
    ramp_weight(pub, args.kp, args.kd, args.weight_ramp_s, up=False, waist_yaw=args.waist_yaw)
    print("[DONE]")

if __name__ == "__main__":
    # python3 movement_playback.py --iface eth0 --csv /home/unitree/unitree_g1_course_exercises/unit1/movements/wave_100hz.csv
    main()
