#!/usr/bin/env python3
"""
arm_sdk_bridge.py
Subscribe:  rt/arm_sdk  (LowCmd_)  ← your CSV/GUI publisher
Publish:    rt/lowcmd   (LowCmd_)  → unitree_mujoco bridge (applies torques)

What it controls:
  - WaistYaw (and optionally WaistRoll/Pitch if your publisher fills them)
  - 10 arm joints: L/R Shoulder Pitch/Roll/Yaw, Elbow Pitch/Roll
Everything else tracks the measured pose from rt/lowstate (no surprises).

Enable logic:
  - Uses motor_cmd[29].q as a boolean "weight/enable" ( > 0.5 = enabled )

Safe & compatible:
  - Works with 23-DOF and 29-DOF: joints that don't exist are skipped.
  - Handles both IDL accessor styles (array attrs or .motor_cmd().at(i) methods).
"""

import os
import time
import threading
from typing import Dict, Optional

import numpy as np

from unitree_sdk2py.core.channel import (
    ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize
)

# Messages (G1 / HG)
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_, MotorCmd_
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_   as LowCmd_default
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_ as LowState_default

from unitree_sdk2py.utils.thread import RecurrentThread
from unitree_sdk2py.utils.crc import CRC

# ---------------- DDS config ----------------
DOMAIN_ID = int(os.getenv("DOMAIN_ID", "1"))
INTERFACE = os.getenv("INTERFACE", "lo")
TOPIC_ARM_SDK   = "rt/arm_sdk"
TOPIC_LOWSTATE  = "rt/lowstate"
TOPIC_LOWCMD    = "rt/lowcmd"

# ---------------- Robot indices (HG / G1) ----------------
kWaistYaw           = 12
kWaistRoll          = 13
kWaistPitch         = 14

kLeftShoulderPitch  = 15
kLeftShoulderRoll   = 16
kLeftShoulderYaw    = 17
kLeftElbowPitch     = 18
kLeftElbowRoll      = 19   # named WristRoll in 29DOF, but on 23DOF it’s elbow roll

kRightShoulderPitch = 22
kRightShoulderRoll  = 23
kRightShoulderYaw   = 24
kRightElbowPitch    = 25
kRightElbowRoll     = 26   # named WristRoll in 29DOF, but on 23DOF it’s elbow roll

CONTROLLED = [
    kWaistYaw, kWaistRoll, kWaistPitch,  # we’ll accept all 3 if provided
    kLeftShoulderPitch,  kLeftShoulderRoll,  kLeftShoulderYaw,
    kLeftElbowPitch,     kLeftElbowRoll,
    kRightShoulderPitch, kRightShoulderRoll, kRightShoulderYaw,
    kRightElbowPitch,    kRightElbowRoll,
]

ENABLE_INDEX = 29  # "weight/enable" slot by convention

# Default gains (same spirit as your examples)
Kp = [
    60, 60, 60, 100, 40, 40,   60, 60, 60, 100, 40, 40,
    60, 40, 40,
    40, 40, 40, 40, 40,        # 15..19
    40,
    40, 40, 40, 40, 40, 40, 40
]
Kd = [
    1, 1, 1, 2, 1, 1,          1, 1, 1, 2, 1, 1,
    1, 1, 1,
    1, 1, 1, 1, 1,             # 15..19
    1,
    1, 1, 1, 1, 1, 1, 1
]

def _clamp(x, lo, hi): return lo if x < lo else (hi if x > hi else x)

def _get_motor_cmd_array(msg: LowCmd_, want_len: int) -> list:
    """Return a python list of MotorCmd_ of length want_len, regardless of IDL accessor flavor."""
    try:
        arr = msg.motor_cmd
    except Exception:
        # accessor API
        arr = [msg.motor_cmd().at(i) for i in range(want_len)]
    return arr

class ArmSdkBridge:
    def __init__(self, ctrl_hz: float = 200.0):
        self.ctrl_dt = 1.0 / max(10.0, float(ctrl_hz))

        self.low_state: Optional[LowState_default] = None
        self.have_mode = False
        self.mode_machine = 0

        # cache latest arm_sdk command (per-joint desired fields)
        self.enabled = False
        self.desired: Dict[int, Dict[str, float]] = {}

        self.num_motors = 35   # HG IDL size; we check LowState to clamp
        self.crc = CRC()

        self.pub = None
        self.sub_lowstate = None
        self.sub_arm = None
        self.thread = None
        self.lock = threading.Lock()

    # ---------- DDS callbacks ----------
    def lowstate_cb(self, msg: LowState_):
        with self.lock:
            self.low_state = msg
            self.num_motors = min(self.num_motors, len(msg.motor_state))
            if not self.have_mode:
                self.mode_machine = msg.mode_machine
                self.have_mode = True

    def arm_cb(self, msg: LowCmd_):
        """Consume rt/arm_sdk: copy only the joints we care about (and that exist)."""
        arr = _get_motor_cmd_array(msg, self.num_motors)
        try:
            en = float(arr[ENABLE_INDEX].q)
            enabled = en > 0.5
        except Exception:
            enabled = True  # if missing, assume enabled
        latest: Dict[int, Dict[str, float]] = {}
        for j in CONTROLLED:
            if j < 0 or j >= self.num_motors:
                continue
            mc = arr[j]
            # be robust to missing fields
            q  = float(getattr(mc, "q",  0.0))
            dq = float(getattr(mc, "dq", 0.0))
            kp = float(getattr(mc, "kp", Kp[j] if j < len(Kp) else 40.0))
            kd = float(getattr(mc, "kd", Kd[j] if j < len(Kd) else 1.0))
            tau= float(getattr(mc, "tau",0.0))
            latest[j] = {"q": q, "dq": dq, "kp": kp, "kd": kd, "tau": tau}

        with self.lock:
            self.enabled = enabled
            self.desired = latest

    # ---------- Control loop ----------
    def _step(self):
        with self.lock:
            ls = self.low_state
            enabled = self.enabled
            desired = self.desired.copy()
            mode_machine = self.mode_machine
            nm = self.num_motors

        if ls is None:
            return

        # base command: track measured pose for all joints (no surprises)
        cmd = LowCmd_default()
        cmd.mode_pr = 0
        cmd.mode_machine = mode_machine

        # choose gains for passthrough tracking (low-ish)
        base_kp = 20.0
        base_kd = 1.0

        # build array safely
        arr = _get_motor_cmd_array(cmd, nm)

        for i in range(nm):
            m = arr[i]
            q_meas  = float(ls.motor_state[i].q)
            dq_meas = float(ls.motor_state[i].dq)
            m.mode = 1
            m.tau  = 0.0
            m.q    = q_meas
            m.dq   = 0.0
            m.kp   = base_kp
            m.kd   = base_kd

        # if enabled: overwrite arms + waist joints with requested PD
        if enabled and desired:
            for j, d in desired.items():
                if j < 0 or j >= nm:
                    continue
                m = arr[j]
                m.q  = float(d["q"])
                m.dq = float(d["dq"])
                m.kp = float(d["kp"])
                m.kd = float(d["kd"])
                m.tau= float(d["tau"])

        cmd.crc = self.crc.Crc(cmd)
        self.pub.Write(cmd)

    # ---------- Setup / run ----------
    def init(self, domain=DOMAIN_ID, iface=INTERFACE):
        print(f"[DDS] DOMAIN_ID={domain} INTERFACE={iface}")
        ChannelFactoryInitialize(domain, iface)

        self.pub = ChannelPublisher(TOPIC_LOWCMD, LowCmd_)
        self.pub.Init()

        self.sub_lowstate = ChannelSubscriber(TOPIC_LOWSTATE, LowState_)
        self.sub_lowstate.Init(self.lowstate_cb, 50)

        self.sub_arm = ChannelSubscriber(TOPIC_ARM_SDK, LowCmd_)
        self.sub_arm.Init(self.arm_cb, 50)

        self.thread = RecurrentThread(interval=self.ctrl_dt, target=self._step, name="arm_sdk_bridge")
        # wait for lowstate & mode
        while self.low_state is None or not self.have_mode:
            time.sleep(0.01)

        print("[START] arm_sdk_bridge online.")
        print(f"        motors seen: {self.num_motors}")
        print("        controlling: Waist(Yaw/Roll/Pitch if provided) + L/R Shoulder(P/R/Y), Elbow(P/R)")
        self.thread.Start()

def main():
    hz = float(os.getenv("CTRL_HZ", "200"))
    bridge = ArmSdkBridge(ctrl_hz=hz)
    bridge.init(DOMAIN_ID, INTERFACE)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[INTERRUPT] Bye.")

if __name__ == "__main__":
    main()
