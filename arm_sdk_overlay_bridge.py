#!/usr/bin/env python3
"""
arm_sdk_overlay_bridge.py
Merge arms (from rt/arm_sdk) onto a baseline LowCmd (rt/lowcmd_base) and publish a single final LowCmd (rt/lowcmd).

Use this if you want to keep AI locomotion (legs) independent, while allowing an arm pipeline (CSV/GUI)
to command waist+arms without interfering with legs.

Pipeline:
  AI server  ---->  rt/lowcmd_base  ----\
                                         +--[ this bridge ]-->  rt/lowcmd  --> simulator
  Arm tool  ---->  rt/arm_sdk       ----/

Notes:
- This bridge is the ONLY writer to rt/lowcmd.
- AI server must publish to rt/lowcmd_base instead of rt/lowcmd.
- Arm tool publishes to rt/arm_sdk (LowCmd with ENABLE gate and only waist+arm joints meaningful).
"""

import os, time, argparse, traceback, threading
from typing import Dict

from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelPublisher, ChannelFactoryInitialize
from unitree_sdk2py.utils.crc import CRC

from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_ as LowCmd
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as LowCmd_default

TOPIC_BASE   = "rt/lowcmd_base"
TOPIC_ARM    = "rt/arm_sdk"
TOPIC_OUT    = "rt/lowcmd"
MOTOR_SIZE   = 35
ENABLE_INDEX = 29 if MOTOR_SIZE > 29 else MOTOR_SIZE - 1
_crc = CRC()

# Indices for waist + arms (0..28 has 29 DOF; waist 12..14, arms 15..28)
ARM_INDICES = list(range(12, 29))

class ArmOverlayBridge:
    def __init__(self, domain: int, iface: str):
        ChannelFactoryInitialize(domain, iface)
        self._lock = threading.Lock()
        self._base: LowCmd = None
        self._arm_cache: Dict[int, Dict[str, float]] = {}
        self._arm_enabled = False

        self.sub_base = ChannelSubscriber(TOPIC_BASE, LowCmd)
        self.sub_base.Init(self._on_base, 200)

        self.sub_arm = ChannelSubscriber(TOPIC_ARM, LowCmd)
        self.sub_arm.Init(self._on_arm, 100)

        self.pub_out = ChannelPublisher(TOPIC_OUT, LowCmd)
        self.pub_out.Init()

        print(f"[ARM-OVERLAY] Ready on domain={domain}, iface={iface}")
        print(f"[ARM-OVERLAY] base='{TOPIC_BASE}', arms='{TOPIC_ARM}', out='{TOPIC_OUT}'")

    def _on_base(self, msg: LowCmd):
        # Baseline from AI; pass-through + optional overlay of arms
        out = msg  # we can reuse and mutate safely (it's a fresh sample)
        if self._arm_enabled and self._arm_cache:
            try:
                arr = out.motor_cmd
            except Exception:
                arr = [out.motor_cmd().at(i) for i in range(MOTOR_SIZE)]
            with self._lock:
                for j, d in self._arm_cache.items():
                    if 0 <= j < len(arr):
                        m = arr[j]
                        m.q   = float(d.get("q", 0.0))
                        m.dq  = float(d.get("dq", 0.0))
                        m.kp  = float(d.get("kp", 0.0))
                        m.kd  = float(d.get("kd", 0.0))
                        m.tau = float(d.get("tau", 0.0))

        try:
            out.crc = _crc.Crc(out)
            self.pub_out.Write(out)
        except Exception:
            traceback.print_exc(limit=6)

    def _on_arm(self, msg: LowCmd):
        # Cache only arm joints; enable flag taken from ENABLE_INDEX.q ( > 0.5 means "apply arms")
        try:
            arr = msg.motor_cmd
        except Exception:
            arr = [msg.motor_cmd().at(i) for i in range(MOTOR_SIZE)]
        try:
            en = float(arr[ENABLE_INDEX].q)
            enabled = en > 0.5
        except Exception:
            enabled = True

        cache = {}
        for j in ARM_INDICES:
            if 0 <= j < len(arr):
                mc = arr[j]
                cache[j] = {
                    "q":   float(getattr(mc, "q", 0.0)),
                    "dq":  float(getattr(mc, "dq", 0.0)),
                    "kp":  float(getattr(mc, "kp", 0.0)),
                    "kd":  float(getattr(mc, "kd", 0.0)),
                    "tau": float(getattr(mc, "tau", 0.0)),
                }
        with self._lock:
            self._arm_cache = cache
            self._arm_enabled = enabled

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", type=int, default=int(os.getenv("DOMAIN_ID", "1")))
    ap.add_argument("--iface", default=os.getenv("INTERFACE", "lo"))
    args = ap.parse_args()

    bridge = ArmOverlayBridge(args.domain, args.iface)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\\n[ARM-OVERLAY] bye.")

if __name__ == "__main__":
    main()
