#!/usr/bin/env python3
"""
arm_sdk_bridge_overlay_v6_safe.py

Purpose
-------
Overlay arm motions onto an AI locomotion baseline **without changing leg behavior** and
without affecting stabilizing joints (waist). This version is tuned to preserve walking
dynamics that you get when publishing directly to `rt/lowcmd` from the LOCO server.

Key differences vs earlier overlay:
- **Arms-only overlay (exclude waist by default).** Default indices: 15..28.
- **Create a NEW LowCmd** from the baseline and publish that (no in-place mutation).
- **Publish only on baseline arrivals** (no background loop) → minimal timing jitter.
- **Overlay q/dq only by default**; keep baseline kp/kd/tau to preserve controller gains.
  (Optional: `--arm_gains` to apply incoming kp/kd/tau as well).

I/O
---
IN  : rt/lowcmd_base  (AI baseline; expected to fully populate legs & waist gains)
IN  : rt/arm_sdk      (arm tool; desired q/dq (+ optional kp/kd/tau))
OUT : rt/lowcmd       (single writer to simulator)

Env overrides
-------------
DOMAIN_ID (default 1), INTERFACE (default 'lo')

Usage
-----
python3 arm_sdk_bridge_overlay_v6_safe.py --domain 1 --iface lo \
    --arm_start 15 --arm_end 28 \
    [--arm_gains]   # if you want to also override kp/kd/tau for arms
"""
import os
import argparse
import traceback
from typing import Dict, Optional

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

def _get_arr(cmd: LowCmd):
    try:
        return cmd.motor_cmd
    except Exception:
        return [cmd.motor_cmd().at(i) for i in range(MOTOR_SIZE)]

class ArmOverlaySafe:
    def __init__(self, arm_start: int, arm_end: int, apply_arm_gains: bool):
        # Indices to overlay
        self.arm_indices = [j for j in range(int(arm_start), int(arm_end)+1)]
        self.apply_arm_gains = bool(apply_arm_gains)

        # State
        self.arm_enabled: bool = False
        self.arm_desired: Dict[int, Dict[str, float]] = {}

        # DDS handles
        self.pub_out: Optional[ChannelPublisher] = None
        self.sub_base: Optional[ChannelSubscriber] = None
        self.sub_arm: Optional[ChannelSubscriber] = None

    # --------- Callbacks ---------
    def arm_cb(self, msg: LowCmd):
        arr = _get_arr(msg)
        # Gate: default False if unavailable
        try:
            en = float(arr[ENABLE_INDEX].q)
            enabled = en > 0.5
        except Exception:
            enabled = False

        cache = {}
        for j in self.arm_indices:
            if 0 <= j < len(arr):
                mc = arr[j]
                cache[j] = {
                    "q":   float(getattr(mc, "q", 0.0)),
                    "dq":  float(getattr(mc, "dq", 0.0)),
                    "kp":  float(getattr(mc, "kp", 0.0)),
                    "kd":  float(getattr(mc, "kd", 0.0)),
                    "tau": float(getattr(mc, "tau", 0.0)),
                }
        self.arm_desired = cache
        self.arm_enabled = enabled

    def base_cb(self, base: LowCmd):
        """On every AI baseline tick, build a NEW LowCmd that mirrors baseline, then overlay arms."""
        try:
            out = LowCmd_default()  # new message
            # Copy header-like fields if present
            try:
                out.mode_pr = getattr(base, "mode_pr", 0)
            except Exception:
                pass
            try:
                out.mode_machine = getattr(base, "mode_machine", 0)
            except Exception:
                pass

            # Copy per-motor fields from baseline
            arr_in  = _get_arr(base)
            arr_out = _get_arr(out)
            N = min(len(arr_in), len(arr_out))
            for i in range(N):
                src = arr_in[i]; dst = arr_out[i]
                dst.mode = getattr(src, "mode", 1)
                dst.q    = float(getattr(src, "q",   0.0))
                dst.dq   = float(getattr(src, "dq",  0.0))
                dst.kp   = float(getattr(src, "kp",  0.0))
                dst.kd   = float(getattr(src, "kd",  0.0))
                dst.tau  = float(getattr(src, "tau", 0.0))

            # Arms overlay (q/dq by default; optionally gains)
            if self.arm_enabled and self.arm_desired:
                for j, d in self.arm_desired.items():
                    if 0 <= j < N:
                        m = arr_out[j]
                        m.q  = float(d["q"])
                        m.dq = float(d["dq"])
                        if self.apply_arm_gains:
                            m.kp  = float(d["kp"])
                            m.kd  = float(d["kd"])
                            m.tau = float(d["tau"])

            out.crc = CRC_CALC.Crc(out)
            self.pub_out.Write(out)
        except Exception:
            traceback.print_exc(limit=8)

    # --------- Setup ---------
    def init(self, domain: int, iface: str):
        print(f"[ARM-OVERLAY v6] DOMAIN_ID={domain} INTERFACE={iface}")
        print(f"[ARM-OVERLAY v6] IN  base : {TOPIC_LOWCMD_BASE}")
        print(f"[ARM-OVERLAY v6] IN  arms : {TOPIC_ARM_SDK} (gate: ENABLE_INDEX={ENABLE_INDEX})")
        print(f"[ARM-OVERLAY v6] OUT final: {TOPIC_LOWCMD_OUT}")
        print(f"[ARM-OVERLAY v6] Overlay indices: {self.arm_indices} (waist excluded by default)")
        print(f"[ARM-OVERLAY v6] Apply arm gains (kp/kd/tau): {self.apply_arm_gains}")

        ChannelFactoryInitialize(domain, iface)
        self.pub_out = ChannelPublisher(TOPIC_LOWCMD_OUT, LowCmd); self.pub_out.Init()
        self.sub_base = ChannelSubscriber(TOPIC_LOWCMD_BASE, LowCmd); self.sub_base.Init(self.base_cb, 400)
        self.sub_arm  = ChannelSubscriber(TOPIC_ARM_SDK,     LowCmd); self.sub_arm.Init(self.arm_cb, 200)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", type=int, default=int(os.getenv("DOMAIN_ID", "1")))
    ap.add_argument("--iface",  default=os.getenv("INTERFACE", "lo"))
    ap.add_argument("--arm_start", type=int, default=15, help="first joint index to overlay (default 15)")
    ap.add_argument("--arm_end",   type=int, default=28, help="last joint index to overlay (default 28)")
    ap.add_argument("--arm_gains", action="store_true", help="also override kp/kd/tau for arms")
    args = ap.parse_args()

    bridge = ArmOverlaySafe(args.arm_start, args.arm_end, args.arm_gains)
    bridge.init(args.domain, args.iface)

    try:
        import time
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\\n[ARM-OVERLAY v6] bye.")

if __name__ == "__main__":
    main()
