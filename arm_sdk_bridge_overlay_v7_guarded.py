#!/usr/bin/env python3
"""
arm_sdk_bridge_overlay_v7_guarded.py

Goal
----
Keep AI walking dynamics identical to direct LOCO, while allowing mild arm poses.
This overlay:
  • Excludes waist (only arms 15..28 by default).
  • Publishes ONLY on baseline ticks (no extra loop).
  • Copies the baseline exactly and then changes ONLY 'q' for arms.
  • Does NOT touch dq/kp/kd/tau/mode — they remain baseline.
  • Applies magnitude clamp (|Δq| <= max_deg) and rate limit (deg/s).
  • Optional first-second warmup where overlay is disabled.

I/O
---
IN  : rt/lowcmd_base  (AI baseline)
IN  : rt/arm_sdk      (arm tool desired q; kp/kd/tau ignored by default)
OUT : rt/lowcmd       (single writer to simulator)

Usage
-----
python3 arm_sdk_bridge_overlay_v7_guarded.py --domain 1 --iface lo \
  --arm_start 15 --arm_end 28 \
  --max_deg 5.0 --max_deg_per_s 60.0 --warmup_s 0.5
"""
import os, time, argparse, traceback
from typing import Dict, Optional, List

from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelPublisher, ChannelFactoryInitialize
from unitree_sdk2py.utils.crc import CRC

from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_   as LowCmd
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as LowCmd_default

TOPIC_LOWCMD_BASE = "rt/lowcmd_base"
TOPIC_ARM_SDK     = "rt/arm_sdk"
TOPIC_LOWCMD_OUT  = "rt/lowcmd"

MOTOR_SIZE   = 35
ENABLE_INDEX = 29 if MOTOR_SIZE > 29 else MOTOR_SIZE - 1
CRC_CALC     = CRC()

def _arr(cmd: LowCmd):
    try:
        return cmd.motor_cmd
    except Exception:
        return [cmd.motor_cmd().at(i) for i in range(MOTOR_SIZE)]

def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x

class GuardedOverlay:
    def __init__(self, arm_start: int, arm_end: int, max_deg: float, max_deg_per_s: float, warmup_s: float):
        self.arm_idx: List[int] = [j for j in range(int(arm_start), int(arm_end)+1)]
        self.max_rad      = abs(max_deg) * 3.141592653589793 / 180.0
        self.max_rad_ps   = abs(max_deg_per_s) * 3.141592653589793 / 180.0
        self.warmup_s     = float(warmup_s)
        self.arm_enabled  = False
        self.arm_q_des    = {}   # idx -> q (rad). We only use 'q'.

        self.pub_out: Optional[ChannelPublisher] = None
        self.sub_base: Optional[ChannelSubscriber] = None
        self.sub_arm: Optional[ChannelSubscriber] = None

        self._last_time: Optional[float] = None
        self._last_q_out: Dict[int, float] = {}  # idx -> last published q
        self._start_time: float = time.time()

    # ---------- Callbacks ----------
    def arm_cb(self, msg: LowCmd):
        arr = _arr(msg)
        # Gate (default disabled)
        try:
            en = float(arr[ENABLE_INDEX].q)
            enabled = en > 0.5
        except Exception:
            enabled = False

        cache = {}
        for j in self.arm_idx:
            if 0 <= j < len(arr):
                cache[j] = float(getattr(arr[j], "q", 0.0))
        self.arm_q_des = cache
        self.arm_enabled = enabled

    def base_cb(self, base: LowCmd):
        now = time.time()

        # Respect warmup window: pass baseline through untouched
        if (now - self._start_time) < self.warmup_s or not self.arm_enabled or not self.arm_q_des:
            out = base
            try:
                out.crc = CRC_CALC.Crc(out)
                self.pub_out.Write(out)
            except Exception:
                traceback.print_exc(limit=6)
            self._last_time = now
            return

        # Copy baseline → new message
        out = LowCmd_default()
        try:
            out.mode_pr = getattr(base, "mode_pr", 0)
        except Exception:
            pass
        try:
            out.mode_machine = getattr(base, "mode_machine", 0)
        except Exception:
            pass

        arr_in  = _arr(base)
        arr_out = _arr(out)
        N = min(len(arr_in), len(arr_out))

        # Time step for rate limiting
        dt = 0.0
        if self._last_time is not None:
            dt = max(0.0005, now - self._last_time)  # avoid zero
        self._last_time = now

        # Copy ALL baseline fields first
        for i in range(N):
            src = arr_in[i]; dst = arr_out[i]
            dst.mode = getattr(src, "mode", 1)
            dst.q    = float(getattr(src, "q",   0.0))
            dst.dq   = float(getattr(src, "dq",  0.0))
            dst.kp   = float(getattr(src, "kp",  0.0))
            dst.kd   = float(getattr(src, "kd",  0.0))
            dst.tau  = float(getattr(src, "tau", 0.0))

        # Overlay ONLY 'q' for arms with clamp + rate limit relative to BASELINE q
        for j, q_des in self.arm_q_des.items():
            if 0 <= j < N:
                base_q = float(getattr(arr_in[j], "q", 0.0))
                # magnitude clamp vs baseline
                q_target = base_q + clamp(q_des - base_q, -self.max_rad, self.max_rad)
                # rate-limit vs last published
                last_q = self._last_q_out.get(j, base_q)
                max_step = self.max_rad_ps * dt
                q_out = last_q + clamp(q_target - last_q, -max_step, max_step)
                arr_out[j].q = q_out
                self._last_q_out[j] = q_out

        try:
            out.crc = CRC_CALC.Crc(out)
            self.pub_out.Write(out)
        except Exception:
            traceback.print_exc(limit=8)

    # ---------- Setup ----------
    def init(self, domain: int, iface: str):
        print(f"[ARM-OVERLAY v7] DOMAIN_ID={domain} INTERFACE={iface}")
        print(f"[ARM-OVERLAY v7] IN  base : {TOPIC_LOWCMD_BASE}")
        print(f"[ARM-OVERLAY v7] IN  arms : {TOPIC_ARM_SDK} (ENABLE gate @ index {ENABLE_INDEX})")
        print(f"[ARM-OVERLAY v7] OUT final: {TOPIC_LOWCMD_OUT}")
        print(f"[ARM-OVERLAY v7] Arm indices: {self.arm_idx}")
        print(f"[ARM-OVERLAY v7] Clamp |Δq|<={self.max_rad:.3f} rad, rate<={self.max_rad_ps:.3f} rad/s; warmup={self.warmup_s:.2f}s")

        ChannelFactoryInitialize(domain, iface)
        self.pub_out  = ChannelPublisher(TOPIC_LOWCMD_OUT, LowCmd);  self.pub_out.Init()
        self.sub_base = ChannelSubscriber(TOPIC_LOWCMD_BASE, LowCmd); self.sub_base.Init(self.base_cb, 400)
        self.sub_arm  = ChannelSubscriber(TOPIC_ARM_SDK,     LowCmd); self.sub_arm.Init(self.arm_cb, 200)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", type=int, default=int(os.getenv("DOMAIN_ID", "1")))
    ap.add_argument("--iface",  default=os.getenv("INTERFACE", "lo"))
    ap.add_argument("--arm_start", type=int, default=15)
    ap.add_argument("--arm_end",   type=int, default=28)
    ap.add_argument("--max_deg",       type=float, default=5.0,  help="max |Δq| from baseline (deg)")
    ap.add_argument("--max_deg_per_s", type=float, default=60.0, help="max rate (deg/s)")
    ap.add_argument("--warmup_s",      type=float, default=0.5,  help="seconds after start to disable overlay")
    args = ap.parse_args()

    bridge = GuardedOverlay(args.arm_start, args.arm_end, args.max_deg, args.max_deg_per_s, args.warmup_s)
    bridge.init(args.domain, args.iface)

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\\n[ARM-OVERLAY v7] bye.")

if __name__ == "__main__":
    main()
