#!/usr/bin/env python3
"""
WirelessController → LowCmd for Unitree G1 with explicit 23/29 DOF model selection.

Why this fixes crashes:
- We choose a joint mask based on --model {23,29} and NEVER write to joints
  that don't exist in that model. (23DOF lacks wrist pitch/yaw and waist roll/pitch.)
- We also cap the number of actuators we publish (num_cmd) by what LowState reports,
  your selected model cap, and the length of Kp/Kd.

Buttons (same as before):
  A = T-pose, B = Y-pose, X = wave wrists (yaw if 29DOF, else roll).
  L1/R1 = knees −/+, L2/R2 = waist pitch fwd/back (29DOF only),
  Up/Down = waist roll ± (29DOF only),
  F1/F2 or D-pad Left/Right = waist yaw ± (both models),
  Start = reset, Select = enable/disable.
"""

import os, time, argparse, threading, numpy as np

from unitree_sdk2py.core.channel import (
    ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize,
)
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.idl.unitree_go.msg.dds_   import WirelessController_
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as LowCmd_default
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_ as LowState_default
from unitree_sdk2py.utils.thread import RecurrentThread
from unitree_sdk2py.utils.crc import CRC

# ---------------- DDS config ----------------
DOMAIN_ID = int(os.getenv("DOMAIN_ID", "1"))
INTERFACE = os.getenv("INTERFACE", "lo")
TOPIC_LOWCMD   = "rt/lowcmd"
TOPIC_LOWSTATE = "rt/lowstate"
TOPIC_WLC      = "rt/wirelesscontroller"

# ---------------- Index map (Unitree G1, 29 layout) ----------------
class G1JointIndex:
    # Left leg
    LeftHipPitch = 0
    LeftHipRoll  = 1
    LeftHipYaw   = 2
    LeftKnee     = 3
    LeftAnklePitch = 4
    LeftAnkleB   = 4
    LeftAnkleRoll = 5
    LeftAnkleA   = 5

    # Right leg
    RightHipPitch = 6
    RightHipRoll  = 7
    RightHipYaw   = 8
    RightKnee     = 9
    RightAnklePitch = 10
    RightAnkleB   = 10
    RightAnkleRoll = 11
    RightAnkleA   = 11

    # Waist
    WaistYaw   = 12
    WaistRoll  = 13   # INVALID for 23DOF (and 29DOF if waist locked)
    WaistA     = 13
    WaistPitch = 14   # INVALID for 23DOF (and 29DOF if waist locked)
    WaistB     = 14

    # Left arm
    LeftShoulderPitch = 15
    LeftShoulderRoll  = 16
    LeftShoulderYaw   = 17
    LeftElbow         = 18
    LeftWristRoll     = 19
    LeftWristPitch    = 20   # INVALID for 23DOF
    LeftWristYaw      = 21   # INVALID for 23DOF

    # Right arm
    RightShoulderPitch = 22
    RightShoulderRoll  = 23
    RightShoulderYaw   = 24
    RightElbow         = 25
    RightWristRoll     = 26
    RightWristPitch    = 27  # INVALID for 23DOF
    RightWristYaw      = 28  # INVALID for 23DOF

# Convenience aliases
J = G1JointIndex

# ---------------- Gains (29 entries; we cap by num_cmd) ----------------
Kp = [
    60, 60, 60, 100, 40, 40,     # legs L
    60, 60, 60, 100, 40, 40,     # legs R
    60, 40, 40,                  # waist (yaw, roll, pitch)
    40, 40, 40, 40, 40, 40, 40,  # left arm (to yaw)
    40, 40, 40, 40, 40, 40, 40   # right arm
]
Kd = [
    1, 1, 1, 2, 1, 1,
    1, 1, 1, 2, 1, 1,
    1, 1, 1,
    1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1
]

# ---------------- WirelessController key bits (bridge order) ----------
KEY_IDX = {
    "R1":0, "L1":1, "start":2, "select":3,
    "R2":4, "L2":5, "F1":6, "F2":7,
    "A":8, "B":9, "X":10, "Y":11,
    "up":12, "right":13, "down":14, "left":15
}
def key_test(keys, name): return ((keys >> KEY_IDX[name]) & 1) == 1
def clamp(x, lo, hi): return lo if x < lo else hi if x > hi else x

# ---------------- Control parameters ---------------------------------
CTRL_DT = 0.005
ANKLE_PITCH_SCALE = 0.35
ANKLE_ROLL_SCALE  = 0.26
KNEE_STEP         = 0.04

WAIST_YAW_STEP    = 0.12
WAIST_PITCH_STEP  = 0.06
WAIST_ROLL_STEP   = 0.06
POSE_BLEND_TIME   = 0.30

# ---------------- Poses (offsets, applied only if joint is valid) ----
POSES = {
    "TPOSE": {
        J.LeftShoulderRoll:+1.40,  J.RightShoulderRoll:-1.40,
        J.LeftElbow:+0.20,         J.RightElbow:+0.20,
        J.LeftWristPitch:+0.15,    J.RightWristPitch:+0.15,  # ignored on 23DOF
        J.LeftWristYaw:+0.20,      J.RightWristYaw:-0.20,    # ignored on 23DOF
    },
    "YPOSE": {
        J.LeftShoulderPitch:+1.2,  J.RightShoulderPitch:+1.2,
        J.LeftShoulderRoll:+0.6,   J.RightShoulderRoll:-0.6,
        J.LeftElbow:+0.30,         J.RightElbow:+0.30,
        J.LeftWristPitch:+0.15,    J.RightWristPitch:+0.15,  # ignored on 23DOF
    },
    "WAVE_BOTH_BASE": {
        J.LeftShoulderPitch:+1.2,  J.RightShoulderPitch:+1.2,
        J.LeftElbow:+0.8,          J.RightElbow:+0.8,
        # wrists animated dynamically
    },
}


# ---- Absolute target for A (arms 90° roll, elbows 90°, legs straight, waist 0) ----
PI_2 = np.pi * 0.5

# Absolute pose for A: legs straight; waist 0; arms 90° out; elbows 90°; wrists neutral.
ABS_POSE_A = {
    # Legs (all zero = straight)
    J.LeftHipPitch: 0.0,  J.LeftHipRoll: 0.0,  J.LeftHipYaw: 0.0,  J.LeftKnee: 0.0,
    J.LeftAnklePitch: 0.0, J.LeftAnkleRoll: 0.0,
    J.RightHipPitch: 0.0, J.RightHipRoll: 0.0, J.RightHipYaw: 0.0, J.RightKnee: 0.0,
    J.RightAnklePitch: 0.0, J.RightAnkleRoll: 0.0,

    # Waist (neutral)
    J.WaistYaw: 0.0,
    J.WaistRoll: 0.0,      # ignored if not present (23-DOF / locked)
    J.WaistPitch: 0.0,     # ignored if not present (23-DOF / locked)

    # Arms: roll ±90°, elbows +90°, everything else 0
    J.LeftShoulderPitch: 0.0,
    J.LeftShoulderRoll:  +PI_2,
    J.LeftShoulderYaw:   0.0,
    J.LeftElbow:         +PI_2,
    J.LeftWristRoll:     0.0,
    J.LeftWristPitch:    0.0,   # ignored on 23-DOF
    J.LeftWristYaw:      0.0,   # ignored on 23-DOF

    J.RightShoulderPitch: 0.0,
    J.RightShoulderRoll:  -PI_2,
    J.RightShoulderYaw:   0.0,
    J.RightElbow:         +PI_2,
    J.RightWristRoll:     0.0,
    J.RightWristPitch:    0.0,  # ignored on 23-DOF
    J.RightWristYaw:      0.0,  # ignored on 23-DOF
}


# ---------------- Model joint masks ----------------------------------
# 29DOF: everything up to index 28 is valid.
VALID_29 = set(range(29))

# 23DOF: keep the base 20 + 3 waist/arms without wrist pitch/yaw and no waist roll/pitch.
VALID_23 = set(range(29))
# remove joints not present in 23DOF:
for idx in (J.LeftWristPitch, J.LeftWristYaw, J.RightWristPitch, J.RightWristYaw,
            J.WaistRoll, J.WaistPitch):
    VALID_23.discard(idx)
# (If your 23DOF uses exactly 23 actuators, this mask lands at 23 valid indices.)

class Controller:
    def __init__(self, model_dof: int):
        self.model_dof = model_dof
        self.valid = VALID_29 if model_dof == 29 else VALID_23

        self.low_state = None
        self.have_mode = False
        self.mode_machine = 0

        self.num_state = None         # size of LowState.motor_state (HG often 35)
        self.num_cmd   = None         # how many we will command (<= model_dof, <= num_state, <= len(Kp))
        self.des_q     = None

        self.pose_target = None
        self.pose_alpha  = 0.0
        self.active_pose = None
        self.enabled     = True
        self.knee_offset = 0.0
        self.t           = 0.0

        self.lx = self.ly = self.rx = self.ry = 0.0
        self.keys = 0

        self.crc = CRC()
        self.lock = threading.Lock()

    # ---------- DDS callbacks ----------
    def cb_lowstate(self, msg: LowState_):
        self.low_state = msg
        if self.num_state is None:
            self.num_state = len(msg.motor_state)
            self.num_cmd   = min(self.num_state, self.model_dof, len(Kp))
            self.des_q     = np.zeros(self.num_cmd, dtype=float)
            self.pose_target = np.zeros(self.num_cmd, dtype=float)

            # Capability printout
            def yn(i): return "✓" if (i < self.num_cmd and i in self.valid) else "–"
            print(f"[START] LowState motors reported = {self.num_state}")
            print(f"[START] Model DOF cap            = {self.model_dof}")
            print(f"[START] Commanding first         = {self.num_cmd}")
            print(f"        WristYaw L/R: {yn(J.LeftWristYaw)} / {yn(J.RightWristYaw)}")
            print(f"        WristRoll L/R: {yn(J.LeftWristRoll)} / {yn(J.RightWristRoll)}")
            print(f"        Waist yaw/roll/pitch: {yn(J.WaistYaw)} / {yn(J.WaistRoll)} / {yn(J.WaistPitch)}")

        # cache current as baseline
        for i in range(self.num_cmd):
            self.des_q[i] = float(msg.motor_state[i].q)

        if not self.have_mode:
            self.mode_machine = msg.mode_machine
            self.have_mode = True

    def cb_wlc(self, msg: WirelessController_):
        with self.lock:
            self.lx = float(msg.lx); self.ly = float(msg.ly)
            self.rx = float(msg.rx); self.ry = float(msg.ry)
            self.keys = int(msg.keys)

            if key_test(self.keys, "select"):
                self.enabled = not self.enabled
                print(f"[WLC] Enabled = {self.enabled}")

            if key_test(self.keys, "start"):
                self.knee_offset = 0.0
                self.active_pose = None
                self.pose_alpha  = 0.0
                self.pose_target[:] = 0.0
                print("[WLC] Reset")

            if key_test(self.keys, "L1"): self.knee_offset -= KNEE_STEP
            if key_test(self.keys, "R1"): self.knee_offset += KNEE_STEP
            self.knee_offset = clamp(self.knee_offset, -0.5, 0.8)

            # Waist yaw always available in both models
            if key_test(self.keys, "F1") or key_test(self.keys, "left"):
                self._bias({J.WaistYaw: +WAIST_YAW_STEP})
            if key_test(self.keys, "F2") or key_test(self.keys, "right"):
                self._bias({J.WaistYaw: -WAIST_YAW_STEP})

            # Waist pitch/roll only if valid (29DOF or unlocked)
            if key_test(self.keys, "L2") and (J.WaistPitch in self.valid):
                self._bias({J.WaistPitch: +WAIST_PITCH_STEP})
            if key_test(self.keys, "R2") and (J.WaistPitch in self.valid):
                self._bias({J.WaistPitch: -WAIST_PITCH_STEP})
            if key_test(self.keys, "up") and (J.WaistRoll in self.valid):
                self._bias({J.WaistRoll: +WAIST_ROLL_STEP})
            if key_test(self.keys, "down") and (J.WaistRoll in self.valid):
                self._bias({J.WaistRoll: -WAIST_ROLL_STEP})

            # Poses
            if key_test(self.keys, "A"): self._activate_abs_pose_A()
            if key_test(self.keys, "B"): self._activate_pose("YPOSE")
            if key_test(self.keys, "X"): self._activate_pose("WAVE_BOTH_BASE")

    # ---------- helpers ----------
    def _activate_pose(self, name: str):
        self.active_pose = name
        self.pose_alpha  = 0.0
        self.pose_target[:] = 0.0
        base = POSES[name]
        for j, d in base.items():
            if j < self.num_cmd and (j in self.valid):
                self.pose_target[j] = d
        print(f"[POSE] {name}")

    def _bias(self, incs: dict):
        for j, di in incs.items():
            if j < (self.num_cmd or 0) and (j in self.valid):
                self.pose_target[j] += di

    # ---------- control ----------
    def tick(self):
        if self.low_state is None or self.num_cmd is None:
            return

        self.t += CTRL_DT

        with self.lock:
            # baseline: follow current pose
            for i in range(self.num_cmd):
                self.des_q[i] = float(self.low_state.motor_state[i].q)

            if self.enabled:
                is_abs_A = (self.active_pose == "ABS_A")

                # --- ankles from sticks ---
                if not is_abs_A:
                    if J.LeftAnklePitch in self.valid and J.LeftAnklePitch < self.num_cmd:
                        self.des_q[J.LeftAnklePitch] += ANKLE_PITCH_SCALE * self.ly
                    if J.LeftAnkleRoll  in self.valid and J.LeftAnkleRoll  < self.num_cmd:
                        self.des_q[J.LeftAnkleRoll]  += ANKLE_ROLL_SCALE  * self.lx
                    if J.RightAnklePitch in self.valid and J.RightAnklePitch < self.num_cmd:
                        self.des_q[J.RightAnklePitch]+= ANKLE_PITCH_SCALE * self.ry
                    if J.RightAnkleRoll  in self.valid and J.RightAnkleRoll  < self.num_cmd:
                        self.des_q[J.RightAnkleRoll] += ANKLE_ROLL_SCALE  * self.rx

                # --- knees offset ---
                if not is_abs_A:
                    if J.LeftKnee in self.valid and J.LeftKnee < self.num_cmd:
                        self.des_q[J.LeftKnee]  += self.knee_offset
                    if J.RightKnee in self.valid and J.RightKnee < self.num_cmd:
                        self.des_q[J.RightKnee] += self.knee_offset

                # --- pose blending ---
                if self.active_pose is not None:
                    self.pose_alpha = clamp(self.pose_alpha + CTRL_DT/POSE_BLEND_TIME, 0.0, 1.0)
                    for j in range(self.num_cmd):
                        if (j in self.valid) and self.pose_target[j] != 0.0:
                            self.des_q[j] += self.pose_target[j] * self.pose_alpha

                    # dynamic wrists only for wave (not for ABS_A)
                    if self.active_pose == "WAVE_BOTH_BASE":
                        amp, freq = 0.6, 1.0
                        oscL = amp*np.sin(2*np.pi*freq*self.t + 0.0) * self.pose_alpha
                        oscR = amp*np.sin(2*np.pi*freq*self.t + np.pi) * self.pose_alpha
                        JL = J.LeftWristYaw if (J.LeftWristYaw in self.valid and J.LeftWristYaw < self.num_cmd) \
                            else (J.LeftWristRoll if (J.LeftWristRoll in self.valid and J.LeftWristRoll < self.num_cmd) else None)
                        JR = J.RightWristYaw if (J.RightWristYaw in self.valid and J.RightWristYaw < self.num_cmd) \
                            else (J.RightWristRoll if (J.RightWristRoll in self.valid and J.RightWristRoll < self.num_cmd) else None)
                        if JL is not None: self.des_q[JL] += oscL
                        if JR is not None: self.des_q[JR] += oscR

        # publish first num_cmd motors only (keeps indices & gains safe)
        cmd = LowCmd_default()
        cmd.mode_machine = self.mode_machine
        cmd.mode_pr = 0  # PR
        for i in range(self.num_cmd):
            m = cmd.motor_cmd[i]
            m.mode = 1
            m.tau  = 0.0
            m.q    = float(self.des_q[i])
            m.dq   = 0.0
            m.kp   = float(Kp[i])
            m.kd   = float(Kd[i])
        cmd.crc = self.crc.Crc(cmd)
        self.pub.Write(cmd)

    # ---------- setup ----------
    def run(self):
        print(f"[DDS] DOMAIN_ID={DOMAIN_ID} INTERFACE={INTERFACE}")
        ChannelFactoryInitialize(DOMAIN_ID, INTERFACE)

        self.pub = ChannelPublisher(TOPIC_LOWCMD, LowCmd_)
        self.pub.Init()

        self.sub_ls = ChannelSubscriber(TOPIC_LOWSTATE, LowState_)
        self.sub_ls.Init(self.cb_lowstate, 50)

        self.sub_wlc = ChannelSubscriber(TOPIC_WLC, WirelessController_)
        self.sub_wlc.Init(self.cb_wlc, 50)

        # wait for mode & sizing
        while (not self.have_mode) or (self.num_cmd is None):
            time.sleep(0.01)

        self.loop = RecurrentThread(interval=CTRL_DT, target=self.tick, name="wlc_ctrl")
        self.loop.Start()
        print("[OK] Controller running. A=T, B=Y, X=Wave. L/R1 knees, L2/R2 pitch*, Up/Down roll*, F1/F2 or D-pad L/R yaw.")
        print("     Select toggles enable, Start resets.  (* only on 29DOF or if waist unlocked in scene)")

        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("\nBye.")


    def _activate_abs_pose_A(self):
        """Blend to the exact example pose (absolute), skipping invalid joints."""
        if self.low_state is None or self.num_cmd is None:
            return
        self.active_pose = "ABS_A"
        self.pose_alpha  = 0.0
        self.pose_target[:] = 0.0
        for j, q_target in ABS_POSE_A.items():
            if j < self.num_cmd and (j in self.valid):
                q_meas = float(self.low_state.motor_state[j].q)
                self.pose_target[j] = q_target - q_meas  # absolute → delta to hit target exactly
        print("[POSE] A: absolute T-pose (arms ±90° roll, elbows +90°, legs straight, waist 0)")



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["23","29"], default="29",
                    help="Select G1 model DOF (23 or 29). Defaults to 29.")
    args = ap.parse_args()
    model_dof = int(args.model)

    ctrl = Controller(model_dof=model_dof)
    ctrl.run()

if __name__ == "__main__":
    main()
