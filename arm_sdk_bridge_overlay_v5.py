#!/usr/bin/env python3
"""
arm_sdk_bridge_overlay_v5.py

Full-featured ARM overlay bridge:
- Subscribes to AI baseline LowCmd on:   rt/lowcmd_base
- Subscribes to arm control LowCmd on:   rt/arm_sdk
- Publishes final LowCmd to simulator:   rt/lowcmd    (single writer)

Behavior:
- Uses the latest AI baseline (typically legs) as the starting point.
- When the arm channel is "enabled" (ENABLE_INDEX.q > 0.5), it overwrites ONLY
  waist + arms indices with those received from rt/arm_sdk. Legs are untouched.
- When the arm channel is disabled, it passes the baseline through unchanged.
- Includes LowState subscription for future extensions (e.g., measured pose feedback).

Environment overrides:
  DOMAIN_ID (default 1), INTERFACE (default 'lo')

Run:
  python3 arm_sdk_bridge_overlay_v5.py --domain 1 --iface lo
"""
import os
import time
import threading
import argparse
import traceback
from typing import Dict, Optional

# DDS Core
from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelPublisher, ChannelFactoryInitialize
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.utils.thread import RecurrentThread

# IDL types
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_ as LowState
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_   as LowCmd
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as LowCmd_default

# Topics
TOPIC_LOWCMD_BASE = "rt/lowcmd_base"   # AI baseline (legs etc.)
TOPIC_ARM_SDK     = "rt/arm_sdk"       # Arm control tool
TOPIC_LOWSTATE    = "rt/lowstate"
TOPIC_LOWCMD_OUT  = "rt/lowcmd"        # Final: single writer to simulator

# Constants
MOTOR_SIZE   = 35
ENABLE_INDEX = 29 if MOTOR_SIZE > 29 else MOTOR_SIZE - 1
CRC_CALC     = CRC()

# Indices to overlay (G1: waist + arms = 12..28 inclusive)
ARM_START, ARM_END = 12, 28
ARM_INDICES = list(range(ARM_START, ARM_END + 1))

def _get_motor_arr(cmd: LowCmd):
    """Safe accessor for motor_cmd array across generated bindings quirks."""
    try:
        return cmd.motor_cmd
    except Exception:
        # Older bindings might require indexed accessors; provide fallback
        return [cmd.motor_cmd().at(i) for i in range(MOTOR_SIZE)]

class ArmSdkOverlayBridge:
    def __init__(self, ctrl_hz: float = 200.0):
        self.ctrl_dt = 1.0 / max(10.0, float(ctrl_hz))

        # State
        self._lock = threading.Lock()
        self._lowstate: Optional[LowState] = None
        self._baseline: Optional[LowCmd]   = None  # Last AI baseline
        self._arm_enabled: bool = False
        self._arm_desired: Dict[int, Dict[str, float]] = {}  # idx -> {q,dq,kp,kd,tau}

        # DDS handles
        self.pub_out: Optional[ChannelPublisher] = None
        self.sub_lowstate: Optional[ChannelSubscriber] = None
        self.sub_base: Optional[ChannelSubscriber] = None
        self.sub_arm: Optional[ChannelSubscriber] = None

        # Control loop (optional; we also republish on baseline callback for low latency)
        self._loop = RecurrentThread(interval=self.ctrl_dt, target=self._tick, name="arm_overlay_loop")

    # ---------------- DDS callbacks ----------------
    def lowstate_cb(self, msg: LowState):
        with self._lock:
            self._lowstate = msg

    def base_cb(self, msg: LowCmd):
        """
        Receive the AI baseline and immediately publish merged result for lowest latency.
        """
        with self._lock:
            self._baseline = msg
            arm_enabled = self._arm_enabled
            arm_desired = dict(self._arm_desired)

        out = msg  # fresh instance per callback; safe to mutate
        if arm_enabled and arm_desired:
            arr = _get_motor_arr(out)
            for j, d in arm_desired.items():
                if 0 <= j < len(arr):
                    m = arr[j]
                    m.q   = float(d.get("q", 0.0))
                    m.dq  = float(d.get("dq", 0.0))
                    m.kp  = float(d.get("kp", 0.0))
                    m.kd  = float(d.get("kd", 0.0))
                    m.tau = float(d.get("tau", 0.0))
        try:
            out.crc = CRC_CALC.Crc(out)
            self.pub_out.Write(out)
        except Exception:
            traceback.print_exc(limit=6)

    def arm_cb(self, msg: LowCmd):
        """
        Cache ONLY waist+arm joints from rt/arm_sdk. Enable gate taken from ENABLE_INDEX.q (>0.5).
        """
        arr = _get_motor_arr(msg)
        # Enable gate (default True if field missing)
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
            self._arm_desired = cache
            self._arm_enabled = enabled

    # ---------------- Optional loop ----------------
    def _tick(self):
        """
        Optional steady republish in case the baseline is slower;
        if no baseline yet, do nothing (never zero legs).
        """
        with self._lock:
            base = self._baseline
            arm_enabled = self._arm_enabled
            arm_desired = dict(self._arm_desired)

        if base is None:
            return

        out = base
        if arm_enabled and arm_desired:
            arr = _get_motor_arr(out)
            for j, d in arm_desired.items():
                if 0 <= j < len(arr):
                    m = arr[j]
                    m.q   = float(d.get("q", 0.0))
                    m.dq  = float(d.get("dq", 0.0))
                    m.kp  = float(d.get("kp", 0.0))
                    m.kd  = float(d.get("kd", 0.0))
                    m.tau = float(d.get("tau", 0.0))

        try:
            out.crc = CRC_CALC.Crc(out)
            self.pub_out.Write(out)
        except Exception:
            traceback.print_exc(limit=6)

    # ---------------- Lifecycle ----------------
    def init(self, domain: int, iface: str):
        print(f"[ARM-OVERLAY] DOMAIN_ID={domain} INTERFACE={iface}")
        ChannelFactoryInitialize(domain, iface)

        self.pub_out = ChannelPublisher(TOPIC_LOWCMD_OUT, LowCmd)
        self.pub_out.Init()

        self.sub_lowstate = ChannelSubscriber(TOPIC_LOWSTATE, LowState)
        self.sub_lowstate.Init(self.lowstate_cb, 50)

        self.sub_base = ChannelSubscriber(TOPIC_LOWCMD_BASE, LowCmd)
        self.sub_base.Init(self.base_cb, 200)  # prefer high rate for minimal latency

        self.sub_arm = ChannelSubscriber(TOPIC_ARM_SDK, LowCmd)
        self.sub_arm.Init(self.arm_cb, 100)

        print("[ARM-OVERLAY] ready.")
        print(f"   IN baseline : {TOPIC_LOWCMD_BASE}")
        print(f"   IN arms     : {TOPIC_ARM_SDK}")
        print(f"   OUT final   : {TOPIC_LOWCMD_OUT}")
        self._loop.Start()

    def spin(self):
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\n[ARM-OVERLAY] bye.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain",  type=int, default=int(os.getenv("DOMAIN_ID", "1")))
    ap.add_argument("--iface",   default=os.getenv("INTERFACE", "lo"))
    ap.add_argument("--rate",    type=float, default=200.0, help="overlay republish rate (Hz)")
    args = ap.parse_args()

    bridge = ArmSdkOverlayBridge(ctrl_hz=args.rate)
    bridge.init(args.domain, args.iface)
    bridge.spin()

if __name__ == "__main__":
    main()
