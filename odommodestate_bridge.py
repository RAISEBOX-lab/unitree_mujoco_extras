#!/usr/bin/env python3
"""
odommodestate_bridge_verbose.py

Subscribe:
  - rt/lowstate         (LowState_)           [required]
  - rt/sportmodestate   (SportModeState_)     [optional, used for pos/vel if available]

Publish:
  - /lf/odommodestate   (SportModeState_)     [~20 Hz]
  - /odommodestate      (SportModeState_)     [~500 Hz]

Verbose: prints every Nth LF/HF publish for monitoring.
"""

import os
import time
import threading

from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,
    ChannelSubscriber,
    ChannelPublisher,
)

# Message types
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_
from unitree_sdk2py.idl.default import unitree_go_msg_dds__SportModeState_ as SportModeState_default
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_ as LowState_default

from unitree_sdk2py.utils.thread import RecurrentThread

# ---------- Config (env) ----------
DOMAIN_ID   = int(os.getenv("DOMAIN_ID", "1"))
INTERFACE   = os.getenv("INTERFACE", "lo")
LF_RATE_HZ  = float(os.getenv("LF_RATE_HZ", "20"))   # low-frequency
HF_RATE_HZ  = float(os.getenv("HF_RATE_HZ", "500"))  # high-frequency

TOPIC_LOWSTATE       = "rt/lowstate"
TOPIC_SPORTMODESTATE = "rt/sportmodestate"
TOPIC_ODO_LF         = "/lf/odommodestate"
TOPIC_ODO_HF         = "/odommodestate"


class OdomModeBridge:
    def __init__(self, lf_hz=20.0, hf_hz=500.0):
        self.dt_lf = 1.0 / max(1.0, float(lf_hz))
        self.dt_hf = 1.0 / max(10.0, float(hf_hz))   # guard

        self.lock = threading.Lock()

        self.lowstate = None
        self.have_lowstate = False
        self.highstate = None
        self.have_highstate = False
        self.warned_no_highstate = False

        # pubs/subs/threads
        self.sub_low = None
        self.sub_high = None
        self.pub_lf = None
        self.pub_hf = None
        self.thread_lf = None
        self.thread_hf = None

        # counters for verbosity
        self.lf_count = 0
        self.hf_count = 0
        self.verbose_every_lf = 5    # print every 5 LF messages (~4 Hz)
        self.verbose_every_hf = 100  # print every 100 HF messages (~5 Hz if 500 Hz base)

    # ---------- DDS callbacks ----------
    def cb_lowstate(self, msg: LowState_):
        with self.lock:
            self.lowstate = msg
            self.have_lowstate = True

    def cb_highstate(self, msg: SportModeState_):
        with self.lock:
            self.highstate = msg
            self.have_highstate = True

    # ---------- Build message ----------
    def _compose_msg(self) -> SportModeState_default:
        with self.lock:
            ls = self.lowstate
            hs = self.highstate
            have_low = self.have_lowstate
            have_high = self.have_highstate

        msg = SportModeState_default()
        msg.position[:] = [0.0, 0.0, 0.0]
        msg.velocity[:] = [0.0, 0.0, 0.0]
        msg.yaw_speed = 0.0

        if have_low and getattr(ls, "imu_state", None) is not None:
            q = getattr(ls.imu_state, "quaternion", None)
            if q is not None and len(q) >= 4:
                msg.imu_state.quaternion[0:4] = [float(q[0]), float(q[1]), float(q[2]), float(q[3])]

            gyro = getattr(ls.imu_state, "gyroscope", None)
            if gyro is not None and len(gyro) >= 3:
                msg.imu_state.gyroscope[0:3] = [float(gyro[0]), float(gyro[1]), float(gyro[2])]
                msg.yaw_speed = float(gyro[2])

            acc = getattr(ls.imu_state, "accelerometer", None)
            if acc is not None and len(acc) >= 3:
                msg.imu_state.accelerometer[0:3] = [float(acc[0]), float(acc[1]), float(acc[2])]

        if have_high and hs is not None:
            try:
                if len(hs.position) >= 3:
                    msg.position[0:3] = [float(hs.position[0]), float(hs.position[1]), float(hs.position[2])]
                if len(hs.velocity) >= 3:
                    msg.velocity[0:3] = [float(hs.velocity[0]), float(hs.velocity[1]), float(hs.velocity[2])]
                msg.yaw_speed = float(getattr(hs, "yaw_speed", msg.yaw_speed))
            except Exception:
                pass
        else:
            if not self.warned_no_highstate:
                print("[WARN] No rt/sportmodestate seen yet; publishing zero position/velocity.")
                self.warned_no_highstate = True

        return msg

    # ---------- Publisher threads ----------
    def _tick_lf(self):
        self.lf_count += 1
        msg = self._compose_msg()
        self.pub_lf.Write(msg)

        if self.lf_count % self.verbose_every_lf == 0:
            print(
                f"[LF] #{self.lf_count:06d} /lf/odommodestate "
                f"pos=({msg.position[0]:+.3f},{msg.position[1]:+.3f},{msg.position[2]:+.3f}) "
                f"vel=({msg.velocity[0]:+.3f},{msg.velocity[1]:+.3f},{msg.velocity[2]:+.3f}) "
                f"yaw_spd={msg.yaw_speed:+.3f} "
                f"quat=({msg.imu_state.quaternion[0]:+.3f},{msg.imu_state.quaternion[1]:+.3f},"
                f"{msg.imu_state.quaternion[2]:+.3f},{msg.imu_state.quaternion[3]:+.3f})"
            )

    def _tick_hf(self):
        self.hf_count += 1
        msg = self._compose_msg()
        self.pub_hf.Write(msg)

        if self.hf_count % self.verbose_every_hf == 0:
            print(
                f"[HF] #{self.hf_count:06d} /odommodestate "
                f"yaw_spd={msg.yaw_speed:+.3f} "
                f"quat=({msg.imu_state.quaternion[0]:+.3f},{msg.imu_state.quaternion[1]:+.3f},"
                f"{msg.imu_state.quaternion[2]:+.3f},{msg.imu_state.quaternion[3]:+.3f})"
            )

    # ---------- Init / Run ----------
    def init(self, domain=DOMAIN_ID, iface=INTERFACE):
        print(f"[DDS] DOMAIN_ID={domain} INTERFACE={iface}")
        ChannelFactoryInitialize(domain, iface)

        self.sub_low = ChannelSubscriber(TOPIC_LOWSTATE, LowState_)
        self.sub_low.Init(self.cb_lowstate, 50)

        try:
            self.sub_high = ChannelSubscriber(TOPIC_SPORTMODESTATE, SportModeState_)
            self.sub_high.Init(self.cb_highstate, 50)
            print(f"[INFO] Subscribed to optional {TOPIC_SPORTMODESTATE} for position/velocity.")
        except Exception as e:
            print(f"[WARN] Could not subscribe {TOPIC_SPORTMODESTATE}: {e}")

        self.pub_lf = ChannelPublisher(TOPIC_ODO_LF, SportModeState_)
        self.pub_lf.Init()
        self.pub_hf = ChannelPublisher(TOPIC_ODO_HF, SportModeState_)
        self.pub_hf.Init()

        t0 = time.time()
        while not self.have_lowstate:
            if time.time() - t0 > 3.0:
                print("[WARN] Still waiting for rt/lowstate…")
                t0 = time.time()
            time.sleep(0.02)

        self.thread_lf = RecurrentThread(interval=self.dt_lf, target=self._tick_lf, name="odommodestate_lf")
        self.thread_hf = RecurrentThread(interval=self.dt_hf, target=self._tick_hf, name="odommodestate_hf")
        self.thread_lf.Start()
        self.thread_hf.Start()

        print(f"[OK] Publishing {TOPIC_ODO_LF} at ~{1.0/self.dt_lf:.1f} Hz "
              f"and {TOPIC_ODO_HF} at ~{1.0/self.dt_hf:.1f} Hz.")
        if self.have_highstate:
            print("[OK] Will forward position/velocity from rt/sportmodestate.")
        else:
            print("[INFO] Until rt/sportmodestate arrives, pos/vel = 0.")

def main():
    bridge = OdomModeBridge(lf_hz=LF_RATE_HZ, hf_hz=HF_RATE_HZ)
    bridge.init(DOMAIN_ID, INTERFACE)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[INTERRUPT] Bye.")

if __name__ == "__main__":
    main()
