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

# -------- Robot config (G1) --------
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
    LeftWristPitch    = 20  # (unused on 23-DOF)
    LeftWristYaw      = 21  # (unused on 23-DOF)
    RightShoulderPitch = 22
    RightShoulderRoll  = 23
    RightShoulderYaw   = 24
    RightElbow         = 25
    RightWristRoll     = 26
    RightWristPitch    = 27  # (unused on 23-DOF)
    RightWristYaw      = 28  # (unused on 23-DOF)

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

class ArmsPoseThenHipKneeSway:
    """
    Stage 1: settle (track current)
    Stage 2: blend to pose:
       Arms:
         - ShoulderPitch (L/R) = +90°  (pi/2)
         - ShoulderYaw   (L/R) = 0
         - ShoulderRoll  L = +90° (pi/2), R = -90° (-pi/2)
       Waist: yaw/roll/pitch → 0
       Legs:  all hip/knee/ankle joints → 0 (straight)
    Stage 3: hold pose + coordinated hip/knee oscillation:
       knee(t) = knee0 + A*sin(2π f t)
       hip (t) = hip0  - A*sin(2π f t)
    """
    def __init__(self):
        # timing
        self.dt = 0.002
        self.settle_time = 1.0
        self.move_time   = 2.0

        # coordinated sway params
        self.HIP_KNEE_AMP_RAD  = np.deg2rad(6.0)   # amplitude of knee/hip motion
        self.HIP_KNEE_FREQ_HZ  = 0.5               # frequency in Hz

        self.t = 0.0
        self.mode_machine = 0
        self.have_mode = False
        self.low_state = None
        self.crc = CRC()

        self.lowcmd_pub = None
        self.lowstate_sub = None
        self.ctrl_thread = None

        # Arm targets
        self.pitch_target = np.pi * 0.5   # +90°
        self.yaw_target   = 0.0
        self.roll_L_target = np.pi * 0.5   # +90°
        self.roll_R_target = -np.pi * 0.5  # -90°

        # Waist targets (zero)
        self.waist_targets = {
            G1JointIndex.WaistYaw:   0.0,
            G1JointIndex.WaistRoll:  0.0,
            G1JointIndex.WaistPitch: 0.0,
        }

        # Leg targets (zero for straight)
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

        self.LP = G1JointIndex.LeftShoulderPitch
        self.LR = G1JointIndex.LeftShoulderRoll
        self.LY = G1JointIndex.LeftShoulderYaw
        self.RP = G1JointIndex.RightShoulderPitch
        self.RR = G1JointIndex.RightShoulderRoll
        self.RY = G1JointIndex.RightShoulderYaw

        # to anchor oscillation after the pose is reached
        self.pose_reached = False
        self.hip0_L = 0.0
        self.hip0_R = 0.0
        self.knee0_L = 0.0
        self.knee0_R = 0.0
        self.t_pose_reached = 0.0

    def init(self, domain=1, iface="lo"):
        ChannelFactoryInitialize(domain, iface)
        self.lowcmd_pub = ChannelPublisher("rt/lowcmd", LowCmd_)
        self.lowcmd_pub.Init()

        self.lowstate_sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.lowstate_sub.Init(self._lowstate_cb, 50)

        self.ctrl_thread = RecurrentThread(interval=self.dt, target=self._step, name="arms_waist_legs_pose")
        while not self.have_mode or self.low_state is None:
            time.sleep(0.01)
        self.ctrl_thread.Start()
        print("[OK] Pose+sway demo running: Arms (pitch=+90, yaw=0, roll L=+90/R=-90), Waist=0, Legs=0, then hip/knee sway.")

    def _lowstate_cb(self, msg: LowState_):
        self.low_state = msg
        if not self.have_mode:
            self.mode_machine = msg.mode_machine
            self.have_mode = True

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
        qLP = des_q[self.LP]; qLR = des_q[self.LR]; qLY = des_q[self.LY]
        des_q[self.LP] = lerp(qLP, self.pitch_target,  alpha)
        des_q[self.LR] = lerp(qLR, self.roll_L_target, alpha)
        des_q[self.LY] = lerp(qLY, self.yaw_target,    alpha)

        qRP = des_q[self.RP]; qRR = des_q[self.RR]; qRY = des_q[self.RY]
        des_q[self.RP] = lerp(qRP, self.pitch_target,  alpha)
        des_q[self.RR] = lerp(qRR, self.roll_R_target, alpha)
        des_q[self.RY] = lerp(qRY, self.yaw_target,    alpha)

        # ---- Waist → 0 ----
        for j, tgt in self.waist_targets.items():
            des_q[j] = lerp(des_q[j], tgt, alpha)

        # ---- Legs → 0 (during blend) ----
        for j in self.leg_joints:
            des_q[j] = lerp(des_q[j], 0.0, alpha)

        # ---- After pose reached: coordinated knee/hip oscillation ----
        if not self.pose_reached and alpha >= 1.0:
            self.pose_reached = True
            self.t_pose_reached = self.t
            # anchor around whatever we ended up with
            self.hip0_L  = des_q[self.LHP]
            self.hip0_R  = des_q[self.RHP]
            self.knee0_L = des_q[self.LKN]
            self.knee0_R = des_q[self.RKN]
            print("[INFO] Pose reached -> starting hip/knee sway.")

        if self.pose_reached:
            phase = 2.0 * np.pi * self.HIP_KNEE_FREQ_HZ * (self.t - self.t_pose_reached)
            osc = self.HIP_KNEE_AMP_RAD * np.sin(phase)

            # knees flex/extend, hips counter-rotate to keep torso more upright
            des_q[self.LKN] = self.knee0_L + osc
            des_q[self.RKN] = self.knee0_R + osc
            des_q[self.LHP] = self.hip0_L  - osc
            des_q[self.RHP] = self.hip0_R  - osc

            # (Optional) keep ankles near 0 for stability; comment out if you want them free
            # des_q[G1JointIndex.LeftAnklePitch]  = 0.0
            # des_q[G1JointIndex.RightAnklePitch] = 0.0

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

    # Optional args: domain_id interface_name
    if len(sys.argv) >= 3:
        domain = int(sys.argv[1]); iface = sys.argv[2]
    else:
        domain = 1; iface = "lo"

    print(f"[DDS] DOMAIN_ID={domain} INTERFACE={iface}")
    demo = ArmsPoseThenHipKneeSway()
    demo.init(domain=domain, iface=iface)

    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nBye.")

if __name__ == "__main__":
    main()
