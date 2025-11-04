#!/usr/bin/env python3
import time
import sys
import numpy as np

from unitree_sdk2py.core.channel import (
    ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize
)
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as LowCmd_default
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_ as LowState_default
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
from unitree_sdk2py.utils.crc import CRC
from unitree_sdk2py.utils.thread import RecurrentThread

# -------- Robot config (G1 29DOF) --------
G1_NUM_MOTOR = 29

class G1JointIndex:
    # Legs
    LeftHipPitch = 0
    LeftHipRoll  = 1
    LeftHipYaw   = 2
    LeftKnee     = 3
    LeftAnklePitch = 4
    LeftAnkleRoll  = 5
    RightHipPitch = 6
    RightHipRoll  = 7
    RightHipYaw   = 8
    RightKnee     = 9
    RightAnklePitch = 10
    RightAnkleRoll  = 11
    # Waist
    WaistYaw   = 12
    WaistRoll  = 13
    WaistPitch = 14
    # Arms
    LeftShoulderPitch = 15
    LeftShoulderRoll  = 16
    LeftShoulderYaw   = 17
    LeftElbow         = 18
    LeftWristRoll     = 19
    LeftWristPitch    = 20
    LeftWristYaw      = 21
    RightShoulderPitch = 22
    RightShoulderRoll  = 23
    RightShoulderYaw   = 24
    RightElbow         = 25
    RightWristRoll     = 26
    RightWristPitch    = 27
    RightWristYaw      = 28

# Gains (same style as your example)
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

class Mode:
    PR = 0
    AB = 1

def lerp(a, b, t): return (1.0 - t) * a + t * b
def clamp(x, lo, hi): return lo if x < lo else hi if x > hi else x

# Hard limits (from your XML)
LIMITS = {
    G1JointIndex.LeftKnee:       (-0.087267, 2.8798),
    G1JointIndex.RightKnee:      (-0.087267, 2.8798),
    G1JointIndex.LeftHipPitch:   (-2.5307,  2.8798),
    G1JointIndex.RightHipPitch:  (-2.5307,  2.8798),
    G1JointIndex.LeftAnklePitch: (-0.87267, 0.5236),
    G1JointIndex.RightAnklePitch:(-0.87267, 0.5236),
}

class ArmsPoseThenHipKneeSway:
    """
    Stage 1: settle (track current)
    Stage 2: blend to pose (arms out, waist=0, legs=0)
    Stage 3: positive-only oscillation:
       osc_pos(t) = A * 0.5 * (1 - cos(2π f t)) in [0, A]
       knee = knee0 + osc_pos + KNEE_EXTRA
       hip  = hip0  - osc_pos + HIP_EXTRA   (HIP_EXTRA lets you bias to keep torso vertical)
       ankle_pitch = ankle0 + ANKLE_FOLLOW_SIGN * ANKLE_FOLLOW_GAIN * osc_pos
         (default ANKLE_FOLLOW_SIGN = -1 to prevent tiptoes)
    """
    def __init__(self):
        # timing
        self.dt = 0.002
        self.settle_time = 1.0
        self.move_time   = 2.0

        # --- Motion knobs ---
        self.OSC_AMP_DEG        = 15.0   # amplitude for osc_pos (0..A)
        self.OSC_FREQ_HZ        = 0.5
        self.KNEE_EXTRA_DEG     = 5.0    # extra constant bend for knees
        self.HIP_EXTRA_DEG      = 0.0    # new: extra constant hip bias (can be ±)
        self.ANKLE_FOLLOW_GAIN  = 1.0
        self.ANKLE_FOLLOW_SIGN  = -1.0   # new: -1 means ankles move opposite to knee/hip to avoid tiptoes

        # internals (radians)
        self.OSC_AMP_RAD    = np.deg2rad(self.OSC_AMP_DEG)
        self.KNEE_EXTRA_RAD = np.deg2rad(self.KNEE_EXTRA_DEG)
        self.HIP_EXTRA_RAD  = np.deg2rad(self.HIP_EXTRA_DEG)

        self.t = 0.0
        self.mode_machine = 0
        self.have_mode = False
        self.low_state = None
        self.crc = CRC()

        self.lowcmd_pub = None
        self.lowstate_sub = None
        self.ctrl_thread = None

        # Arm targets: T-pose w/ yaw=0, pitch=+90°, roll mirrored
        self.pitch_target = np.pi * 0.5
        self.yaw_target   = 0.0
        self.roll_L_target =  np.pi * 0.5
        self.roll_R_target = -np.pi * 0.5

        # Waist → 0
        self.waist_targets = {
            G1JointIndex.WaistYaw:   0.0,
            G1JointIndex.WaistRoll:  0.0,
            G1JointIndex.WaistPitch: 0.0,
        }

        # Legs → 0 in the pose
        self.leg_joints = [
            G1JointIndex.LeftHipPitch,  G1JointIndex.LeftHipRoll,  G1JointIndex.LeftHipYaw,
            G1JointIndex.LeftKnee,      G1JointIndex.LeftAnklePitch, G1JointIndex.LeftAnkleRoll,
            G1JointIndex.RightHipPitch, G1JointIndex.RightHipRoll, G1JointIndex.RightHipYaw,
            G1JointIndex.RightKnee,     G1JointIndex.RightAnklePitch, G1JointIndex.RightAnkleRoll,
        ]

        # indices shortcuts
        self.LHP = G1JointIndex.LeftHipPitch
        self.RHP = G1JointIndex.RightHipPitch
        self.LKN = G1JointIndex.LeftKnee
        self.RKN = G1JointIndex.RightKnee
        self.LAP = G1JointIndex.LeftAnklePitch
        self.RAP = G1JointIndex.RightAnklePitch

        self.LP = G1JointIndex.LeftShoulderPitch
        self.LR = G1JointIndex.LeftShoulderRoll
        self.LY = G1JointIndex.LeftShoulderYaw
        self.RP = G1JointIndex.RightShoulderPitch
        self.RR = G1JointIndex.RightShoulderRoll
        self.RY = G1JointIndex.RightShoulderYaw

        # anchors after pose
        self.pose_reached = False
        self.hip0_L = self.hip0_R = 0.0
        self.knee0_L = self.knee0_R = 0.0
        self.ankle0_L = self.ankle0_R = 0.0
        self.t_pose_reached = 0.0

    def init(self, domain=None, iface=None):
        # ChannelFactoryInitialize behavior:
        # - If no domain/iface -> use defaults inside the SDK
        # - If both provided   -> use ChannelFactoryInitialize(domain, iface)
        if domain is None or iface is None:
            ChannelFactoryInitialize()
        else:
            ChannelFactoryInitialize(domain, iface)

        self.lowcmd_pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.lowcmd_pub.Init()

        self.lowstate_sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.lowstate_sub.Init(self._lowstate_cb, 50)

        self.ctrl_thread = RecurrentThread(interval=self.dt, target=self._step, name="arms_waist_legs_pose")
        while not self.have_mode or self.low_state is None:
            time.sleep(0.01)
        self.ctrl_thread.Start()
        print("[OK] Pose+squat demo running: ankles follow with sign=-1, hip has extra bias knob.")

    def _lowstate_cb(self, msg: LowState_):
        self.low_state = msg
        if not self.have_mode:
            self.mode_machine = msg.mode_machine
            self.have_mode = True

    def _clamp_joint(self, j, q):
        lo, hi = LIMITS.get(j, (-10.0, 10.0))
        return clamp(q, lo, hi)

    def _step(self):
        if self.low_state is None:
            return
        self.t += self.dt

        # Stage timing/blending
        if self.t < self.settle_time:
            alpha = 0.0
        elif self.t < self.settle_time + self.move_time:
            alpha = (self.t - self.settle_time) / self.move_time
        else:
            alpha = 1.0

        des_q = [float(self.low_state.motor_state[i].q) for i in range(G1_NUM_MOTOR)]

        # ---- Arms → target pose ----
        des_q[self.LP] = lerp(des_q[self.LP], self.pitch_target,  alpha)
        des_q[self.LR] = lerp(des_q[self.LR], self.roll_L_target, alpha)
        des_q[self.LY] = lerp(des_q[self.LY], self.yaw_target,    alpha)

        des_q[self.RP] = lerp(des_q[self.RP], self.pitch_target,  alpha)
        des_q[self.RR] = lerp(des_q[self.RR], self.roll_R_target, alpha)
        des_q[self.RY] = lerp(des_q[self.RY], self.yaw_target,    alpha)

        # ---- Waist → 0 ----
        for j, tgt in self.waist_targets.items():
            des_q[j] = lerp(des_q[j], tgt, alpha)

        # ---- Legs → 0 (during blend) ----
        for j in self.leg_joints:
            des_q[j] = lerp(des_q[j], 0.0, alpha)

        # ---- After pose reached: positive-only osc for knees/hips; ankles follow with sign ----
        if not self.pose_reached and alpha >= 1.0:
            self.pose_reached = True
            self.t_pose_reached = self.t
            self.hip0_L  = des_q[self.LHP]
            self.hip0_R  = des_q[self.RHP]
            self.knee0_L = des_q[self.LKN]
            self.knee0_R = des_q[self.RKN]
            self.ankle0_L = des_q[self.LAP]
            self.ankle0_R = des_q[self.RAP]
            print("[INFO] Pose reached -> starting positive-only knee/hip with ankle follow (sign "
                  f"{self.ANKLE_FOLLOW_SIGN:+.0f}).")

        if self.pose_reached:
            phase = 2.0 * np.pi * self.OSC_FREQ_HZ * (self.t - self.t_pose_reached)
            # Positive-only smooth osc: 0..A..0 (never negative)
            osc_pos = self.OSC_AMP_RAD * 0.5 * (1.0 - np.cos(phase))  # in [0, A]

            # Knees bend + extra
            knee_L = self._clamp_joint(self.LKN, self.knee0_L + osc_pos + self.KNEE_EXTRA_RAD)
            knee_R = self._clamp_joint(self.RKN, self.knee0_R + osc_pos + self.KNEE_EXTRA_RAD)

            # Hips counter-rotate with extra bias
            hip_L  = self._clamp_joint(self.LHP, self.hip0_L  - osc_pos + self.HIP_EXTRA_RAD)
            hip_R  = self._clamp_joint(self.RHP, self.hip0_R  - osc_pos + self.HIP_EXTRA_RAD)

            # Ankles follow with sign (default -1 to avoid tiptoes)
            ankle_delta = self.ANKLE_FOLLOW_SIGN * self.ANKLE_FOLLOW_GAIN * osc_pos
            ankle_L = self._clamp_joint(self.LAP, self.ankle0_L + ankle_delta)
            ankle_R = self._clamp_joint(self.RAP, self.ankle0_R + ankle_delta)

            des_q[self.LKN] = knee_L
            des_q[self.RKN] = knee_R
            des_q[self.LHP] = hip_L
            des_q[self.RHP] = hip_R
            des_q[self.LAP] = ankle_L
            des_q[self.RAP] = ankle_R

        # Build and send command
        cmd = LowCmd_default()
        cmd.mode_pr = Mode.PR
        cmd.mode_machine = self.mode_machine

        for i in range(G1_NUM_MOTOR):
            m = cmd.motor_cmd[i]
            m.mode = 1
            m.tau  = 0.0
            m.q    = des_q[i]
            m.dq   = 0.0
            m.kp   = float(Kp[i])
            m.kd   = float(Kd[i])

        cmd.crc = self.crc.Crc(cmd)
        self.lowcmd_pub.Write(cmd)

def main():
    print("WARNING: Ensure a clear area around the robot.")
    input("Press Enter to continue...")

    # Optional args (now following the same pattern as other scripts):
    #   python3 script.py               -> default DDS (ChannelFactoryInitialize())
    #   python3 script.py lo            -> iface="lo", domain=1
    #   python3 script.py lo 0          -> iface="lo", domain=0
    if len(sys.argv) >= 3:
        iface = sys.argv[1]
        domain = int(sys.argv[2])
    elif len(sys.argv) == 2:
        iface = sys.argv[1]
        domain = 1
    else:
        iface = None
        domain = None

    if domain is None or iface is None:
        print("[DDS] Using default DDS init (ChannelFactoryInitialize()).")
    else:
        print(f"[DDS] DOMAIN_ID={domain} INTERFACE={iface}")

    demo = ArmsPoseThenHipKneeSway()
    # Quick knobs from CLI (optional): amp deg, freq, knee extra deg, hip extra deg, ankle gain, ankle sign
    # Example (updated order): python3 script.py lo 0 20 0.6 8 -3 1.0 -1
    if len(sys.argv) >= 4:  demo.OSC_AMP_DEG       = float(sys.argv[3]); demo.OSC_AMP_RAD = np.deg2rad(demo.OSC_AMP_DEG)
    if len(sys.argv) >= 5:  demo.OSC_FREQ_HZ       = float(sys.argv[4])
    if len(sys.argv) >= 6:  demo.KNEE_EXTRA_DEG    = float(sys.argv[5]); demo.KNEE_EXTRA_RAD = np.deg2rad(demo.KNEE_EXTRA_DEG)
    if len(sys.argv) >= 7:  demo.HIP_EXTRA_DEG     = float(sys.argv[6]); demo.HIP_EXTRA_RAD  = np.deg2rad(demo.HIP_EXTRA_DEG)
    if len(sys.argv) >= 8:  demo.ANKLE_FOLLOW_GAIN = float(sys.argv[7])
    if len(sys.argv) >= 9:  demo.ANKLE_FOLLOW_SIGN = float(sys.argv[8])

    demo.init(domain=domain, iface=iface)

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nBye.")

if __name__ == "__main__":
    main()
