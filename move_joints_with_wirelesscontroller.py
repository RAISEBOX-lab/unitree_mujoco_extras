#!/usr/bin/env python3
"""
WirelessController → LowCmd for Unitree G1 (29DOF) with arm/waist poses and wrist animation.

Mappings:
  Sticks:
    Left  (lx, ly) → Left  ankle (roll, pitch)
    Right (rx, ry) → Right ankle (roll, pitch)

  Buttons:
    L1/R1      → Knees offset − / +
    A          → T-pose (arms out; wrists slightly yawed)
    B          → Y-pose (both arms raised, slight elbow bend)
    X          → Wave Both (both arms up; both wrists yaw oscillate, opposite phase)
    F1/F2      → Waist yaw step left/right
    L2/R2      → Waist pitch step forward/back
    D-pad U/D  → Waist roll step ±
    Start      → Zero all offsets/poses
    Select     → Toggle enable

Safety:
  - Commands are deltas from the *measured* pose each cycle.
  - Hard joint limits (from XML) + soft per-joint caps.
"""

import os
import time
import threading
import numpy as np

from unitree_sdk2py.core.channel import (
    ChannelPublisher,
    ChannelSubscriber,
    ChannelFactoryInitialize,
)

# G1 messages
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as LowCmd_default
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_ as LowState_default

# Wireless controller (same as GUI publisher)
from unitree_sdk2py.idl.unitree_go.msg.dds_ import WirelessController_

from unitree_sdk2py.utils.thread import RecurrentThread
from unitree_sdk2py.utils.crc import CRC

# ---------------- DDS config ----------------
DOMAIN_ID = int(os.getenv("DOMAIN_ID", "1"))
INTERFACE = os.getenv("INTERFACE", "lo")
TOPIC_LOWCMD   = "rt/lowcmd"
TOPIC_LOWSTATE = "rt/lowstate"
TOPIC_WLC      = "rt/wirelesscontroller"

# ---------------- Robot config (G1) ----------------
G1_NUM_MOTOR = 29

# Joint indices (as per your XML / G1JointIndex)
L_HIP_PITCH, L_HIP_ROLL, L_HIP_YAW, L_KNEE, L_ANKLE_PITCH, L_ANKLE_ROLL = 0, 1, 2, 3, 4, 5
R_HIP_PITCH, R_HIP_ROLL, R_HIP_YAW, R_KNEE, R_ANKLE_PITCH, R_ANKLE_ROLL = 6, 7, 8, 9, 10, 11
WAIST_YAW, WAIST_ROLL, WAIST_PITCH = 12, 13, 14
L_SH_PITCH, L_SH_ROLL, L_SH_YAW, L_ELB, L_WR_ROLL, L_WR_PITCH, L_WR_YAW = 15,16,17,18,19,20,21
R_SH_PITCH, R_SH_ROLL, R_SH_YAW, R_ELB, R_WR_ROLL, R_WR_PITCH, R_WR_YAW = 22,23,24,25,26,27,28

# Hard limits (from your XML)
LIMITS = {
    # ankles & knees
    L_ANKLE_PITCH: (-0.87267,  0.5236),  L_ANKLE_ROLL:  (-0.2618, 0.2618),
    R_ANKLE_PITCH: (-0.87267,  0.5236),  R_ANKLE_ROLL:  (-0.2618, 0.2618),
    L_KNEE:        (-0.087267, 2.8798),  R_KNEE:        (-0.087267, 2.8798),
    # waist
    WAIST_YAW:     (-2.618, 2.618),      WAIST_ROLL:    (-0.52,   0.52),
    WAIST_PITCH:   (-0.52,  0.52),
    # left arm
    L_SH_PITCH:    (-3.0892, 2.6704),    L_SH_ROLL:     (-1.5882, 2.2515),
    L_SH_YAW:      (-2.618,  2.618),     L_ELB:         (-1.0472, 2.0944),
    L_WR_ROLL:     (-1.97222,1.97222),   L_WR_PITCH:    (-1.61443,1.61443),
    L_WR_YAW:      (-1.61443,1.61443),
    # right arm
    R_SH_PITCH:    (-3.0892, 2.6704),    R_SH_ROLL:     (-2.2515, 1.5882),
    R_SH_YAW:      (-2.618,  2.618),     R_ELB:         (-1.0472, 2.0944),
    R_WR_ROLL:     (-1.97222,1.97222),   R_WR_PITCH:    (-1.61443,1.61443),
    R_WR_YAW:      (-1.61443,1.61443),
}

# Gains (your sets)
Kp = [
    60, 60, 60, 100, 40, 40,
    60, 60, 60, 100, 40, 40,
    60, 40, 40,
    40, 40, 40, 40, 40, 40, 40,
    40, 40, 40, 40, 40, 40, 40
]
Kd = [
    1, 1, 1, 2, 1, 1,
    1, 1, 1, 2, 1, 1,
    1, 1, 1,
    1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1
]

# Wireless key bits (bridge order)
KEY_IDX = {
    "R1":0, "L1":1, "start":2, "select":3,
    "R2":4, "L2":5, "F1":6, "F2":7,
    "A":8, "B":9, "X":10, "Y":11,
    "up":12, "right":13, "down":14, "left":15
}

def clamp(x, lo, hi): return lo if x < lo else hi if x > hi else x

# -------- Control parameters --------
CTRL_DT = 0.005   # 200 Hz
ANKLE_PITCH_SCALE = 0.35
ANKLE_ROLL_SCALE  = 0.26
KNEE_STEP         = 0.04

WAIST_YAW_STEP    = 0.10
WAIST_PITCH_STEP  = 0.06
WAIST_ROLL_STEP   = 0.06

POSE_BLEND_TIME   = 0.30  # seconds blend-in/out

# Soft per-joint delta caps (safety)
SOFT_MAX =  {
    # arms
    L_SH_PITCH:1.8, L_SH_ROLL:1.8, L_SH_YAW:1.8, L_ELB:1.5, L_WR_ROLL:1.0, L_WR_PITCH:1.0, L_WR_YAW:1.0,
    R_SH_PITCH:1.8, R_SH_ROLL:1.8, R_SH_YAW:1.8, R_ELB:1.5, R_WR_ROLL:1.0, R_WR_PITCH:1.0, R_WR_YAW:1.0,
    # waist
    WAIST_YAW:1.2, WAIST_ROLL:0.4, WAIST_PITCH:0.4,
    # legs we touch
    L_KNEE:0.8, R_KNEE:0.8,
    L_ANKLE_PITCH:0.35, L_ANKLE_ROLL:0.26, R_ANKLE_PITCH:0.35, R_ANKLE_ROLL:0.26,
}

# -------- Pose library (offsets relative to measured q) --------
# Adjust signs if your model’s sense is flipped.
POSES = {
    # A → TPOSE: arms out; slight wrist yaw for visibility
    "TPOSE": {
        L_SH_ROLL:+1.40,  R_SH_ROLL:-1.40,
        L_ELB:+0.20,      R_ELB:+0.20,
        L_SH_YAW:0.00,    R_SH_YAW:0.00,
        L_SH_PITCH:0.00,  R_SH_PITCH:0.00,
        L_WR_PITCH:+0.15, R_WR_PITCH:+0.15,
        L_WR_YAW:+0.20,   R_WR_YAW:-0.20,
    },
    # B → YPOSE: both arms raised like a "Y"
    "YPOSE": {
        L_SH_PITCH:+1.2,  R_SH_PITCH:+1.2,   # raise up
        L_SH_ROLL:+0.6,   R_SH_ROLL:-0.6,    # spread outward a bit
        L_ELB:+0.30,      R_ELB:+0.30,       # gentle bend
        L_WR_PITCH:+0.15, R_WR_PITCH:+0.15,
        L_WR_YAW:0.0,     R_WR_YAW:0.0,
    },
    # X → WAVE_BOTH: base pose (arms up); wrists will animate in control loop
    "WAVE_BOTH": {
        L_SH_PITCH:+1.2,  R_SH_PITCH:+1.2,
        L_ELB:+0.8,       R_ELB:+0.8,
        L_WR_YAW:+0.20,   R_WR_YAW:-0.20,    # starting yaw, animation adds on top
    },
}

POSE_BUTTON = {
    "A": "TPOSE",
    "B": "YPOSE",
    "X": "WAVE_BOTH",
    # (Y unused now; keep free for something else)
}

class ControllerState:
    def __init__(self):
        self.lx = self.ly = self.rx = self.ry = 0.0
        self.keys = 0
        self.enabled = True
        self.knee_offset = 0.0
        # pose blending
        self.active_pose = None
        self.pose_alpha = 0.0  # 0→no pose, 1→full
        self.pose_target = np.zeros(G1_NUM_MOTOR)

    def key(self, name): return ((self.keys >> KEY_IDX[name]) & 1) == 1

class WLCToLowCmd:
    def __init__(self):
        self.state = ControllerState()
        self.state_lock = threading.Lock()

        self.low_state = None
        self.have_mode = False
        self.mode_machine = 0

        self.des_q = np.zeros(G1_NUM_MOTOR)
        self.des_init_ready = False

        self.crc = CRC()
        self.time_s = 0.0  # for animations (e.g., wrist wave)

    # ---------- DDS callbacks ----------
    def lowstate_cb(self, msg: LowState_):
        self.low_state = msg
        if not self.des_init_ready:
            try:
                for i in range(G1_NUM_MOTOR):
                    self.des_q[i] = float(msg.motor_state[i].q)
                self.des_init_ready = True
            except Exception:
                pass
        if not self.have_mode:
            self.mode_machine = msg.mode_machine
            self.have_mode = True

    def wlc_cb(self, msg: WirelessController_):
        with self.state_lock:
            self.state.lx = float(msg.lx); self.state.ly = float(msg.ly)
            self.state.rx = float(msg.rx); self.state.ry = float(msg.ry)
            self.state.keys = int(msg.keys)

            # Toggle enable
            if self.state.key("select"):
                self.state.enabled = not self.state.enabled
                print(f"[WLC] Enabled = {self.state.enabled}")

            # Reset all offsets/poses
            if self.state.key("start"):
                self.state.knee_offset = 0.0
                self.state.active_pose = None
                self.state.pose_alpha = 0.0
                self.state.pose_target[:] = 0.0
                print("[WLC] Offsets reset")

            # Knees
            if self.state.key("L1"):
                self.state.knee_offset -= KNEE_STEP
            if self.state.key("R1"):
                self.state.knee_offset += KNEE_STEP
            self.state.knee_offset = clamp(self.state.knee_offset, -0.5, 0.8)

            # Waist steps (accumulate in pose_target; clamped later)
            if self.state.key("F1"):  # yaw left
                self._add_pose_bias({WAIST_YAW: +WAIST_YAW_STEP})
            if self.state.key("F2"):  # yaw right
                self._add_pose_bias({WAIST_YAW: -WAIST_YAW_STEP})
            if self.state.key("L2"):  # pitch forward
                self._add_pose_bias({WAIST_PITCH: +WAIST_PITCH_STEP})
            if self.state.key("R2"):  # pitch back
                self._add_pose_bias({WAIST_PITCH: -WAIST_PITCH_STEP})
            if self.state.key("up"):
                self._add_pose_bias({WAIST_ROLL: +WAIST_ROLL_STEP})
            if self.state.key("down"):
                self._add_pose_bias({WAIST_ROLL: -WAIST_ROLL_STEP})

            # Pose buttons
            for btn, pose_name in POSE_BUTTON.items():
                if self.state.key(btn):
                    self._activate_pose(pose_name)

    def _activate_pose(self, pose_name: str):
        self.state.active_pose = pose_name
        self.state.pose_alpha = 0.0  # start blending in
        self.state.pose_target[:] = 0.0
        for j, d in POSES[pose_name].items():
            self.state.pose_target[j] = d
        print(f"[POSE] {pose_name} activated")

    def _add_pose_bias(self, incs: dict):
        for j, di in incs.items():
            self.state.pose_target[j] += di

    # ---------- Control loop ----------
    def write_lowcmd(self):
        if self.low_state is None or not self.des_init_ready:
            return

        self.time_s += CTRL_DT  # advance animation time

        with self.state_lock:
            st = self.state

            # baseline: current measured pose
            for i in range(G1_NUM_MOTOR):
                self.des_q[i] = float(self.low_state.motor_state[i].q)

            if st.enabled:
                # ankles from sticks
                self._apply_delta(L_ANKLE_PITCH, ANKLE_PITCH_SCALE * st.ly)
                self._apply_delta(L_ANKLE_ROLL,  ANKLE_ROLL_SCALE  * st.lx)
                self._apply_delta(R_ANKLE_PITCH, ANKLE_PITCH_SCALE * st.ry)
                self._apply_delta(R_ANKLE_ROLL,  ANKLE_ROLL_SCALE  * st.rx)

                # knees from offset
                self._apply_delta(L_KNEE, st.knee_offset)
                self._apply_delta(R_KNEE, st.knee_offset)

                # pose blending (static components)
                if st.active_pose is not None:
                    st.pose_alpha = clamp(st.pose_alpha + CTRL_DT/POSE_BLEND_TIME, 0.0, 1.0)
                    for j in range(G1_NUM_MOTOR):
                        tgt = st.pose_target[j]
                        if tgt != 0.0:
                            self._apply_delta(j, tgt * st.pose_alpha)

                    # dynamic part: Wave Both → animate both wrist yaws with opposite phase
                    if st.active_pose == "WAVE_BOTH":
                        amp  = 0.6
                        freq = 1.0  # Hz
                        osc_L = amp * np.sin(2.0 * np.pi * freq * self.time_s + 0.0)
                        osc_R = amp * np.sin(2.0 * np.pi * freq * self.time_s + np.pi)
                        self._apply_delta(L_WR_YAW, osc_L * st.pose_alpha)
                        self._apply_delta(R_WR_YAW, osc_R * st.pose_alpha)

            # else disabled: track measured pose (already set)

        # publish LowCmd (bridge converts to torque)
        cmd = LowCmd_default()
        cmd.mode_machine = self.mode_machine
        cmd.mode_pr = 0  # PR

        for i in range(G1_NUM_MOTOR):
            m = cmd.motor_cmd[i]
            m.mode = 1
            m.tau  = 0.0
            m.q    = float(self.des_q[i])
            m.dq   = 0.0
            m.kp   = float(Kp[i])
            m.kd   = float(Kd[i])

        cmd.crc = self.crc.Crc(cmd)
        self.lowcmd_pub.Write(cmd)

    def _apply_delta(self, joint_idx: int, delta: float):
        """Apply a delta to current measured joint, clamped by hard limits and soft caps."""
        q_meas = float(self.low_state.motor_state[joint_idx].q)
        lo, hi = LIMITS.get(joint_idx, (-10.0, 10.0))
        dmax   = SOFT_MAX.get(joint_idx, 0.8)
        q_des  = clamp(q_meas + clamp(delta, -dmax, dmax), lo, hi)
        self.des_q[joint_idx] = q_des

    # ---------- Setup ----------
    def init(self):
        ChannelFactoryInitialize(DOMAIN_ID, INTERFACE)

        self.lowcmd_pub = ChannelPublisher(TOPIC_LOWCMD, LowCmd_)
        self.lowcmd_pub.Init()

        self.lowstate_sub = ChannelSubscriber(TOPIC_LOWSTATE, LowState_)
        self.lowstate_sub.Init(self.lowstate_cb, 50)

        self.wlc_sub = ChannelSubscriber(TOPIC_WLC, WirelessController_)
        self.wlc_sub.Init(self.wlc_cb, 50)

        self.ctrl_thread = RecurrentThread(interval=CTRL_DT, target=self.write_lowcmd, name="wlc_control")
        while not self.have_mode:
            time.sleep(0.01)
        self.ctrl_thread.Start()
        print("[OK] Controller started. A=T, B=Y, X=WaveBoth. 'select' toggles enable, 'start' resets.")

def main():
    print(f"[DDS] DOMAIN_ID={DOMAIN_ID} INTERFACE={INTERFACE}")
    ctrl = WLCToLowCmd()
    ctrl.init()
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nBye.")

if __name__ == "__main__":
    main()
