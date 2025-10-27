#!/usr/bin/env python3
"""
arm_sdk_dummy_bridge.py
Subscribe to rt/arm_sdk (LowCmd_) and just print what arrives.

- No MuJoCo access.
- Works with Unitree hg IDL (G1).
- Robust to IDL accessor variants (attr vs method getters).

Example:
  python3 arm_sdk_dummy_bridge.py --iface lo --domain 1 --print-every 10
"""

import argparse
import signal
import sys
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_

TOPIC_ARM_SDK = "rt/arm_sdk"

# ----------------- Joint indices (match your convention) -----------------
kWaistYaw           = 12
kLeftShoulderPitch  = 15
kLeftShoulderRoll   = 16
kLeftShoulderYaw    = 17
kLeftElbowPitch     = 18
kLeftElbowRoll      = 19
kRightShoulderPitch = 22
kRightShoulderRoll  = 23
kRightShoulderYaw   = 24
kRightElbowPitch    = 25
kRightElbowRoll     = 26

ARM_JOINTS = [
    kLeftShoulderPitch,  kLeftShoulderRoll,  kLeftShoulderYaw,
    kLeftElbowPitch,     kLeftElbowRoll,
    kRightShoulderPitch, kRightShoulderRoll, kRightShoulderYaw,
    kRightElbowPitch,    kRightElbowRoll,
]

# ----------------- IDL helpers (read-safe) -----------------

def _motor_node(msg: LowCmd_, idx: int):
    """
    Return the motor_cmd[i] node and the access style.
    style = 'method' → node.q(), node.kp(), ...
    style = 'attr'   → node.q,  node.kp,  ...
    """
    try:
        node = msg.motor_cmd().at(idx)  # some bindings
        return node, "method"
    except Exception:
        try:
            node = msg.motor_cmd[idx]   # other bindings
            return node, "attr"
        except Exception as e:
            raise RuntimeError(f"Cannot access motor_cmd[{idx}]: {e}")

def _get_field(node, style: str, name: str, default=None):
    """Read node.name with either method or attribute style."""
    try:
        if style == "method":
            getter = getattr(node, name)
            return getter()
        else:
            return getattr(node, name)
    except Exception:
        return default

def _len_motor_cmd(msg: LowCmd_) -> int:
    """Try to determine motor_cmd length from IDL container."""
    try:
        return msg.motor_cmd().size()
    except Exception:
        pass
    try:
        return len(msg.motor_cmd)
    except Exception:
        return 35  # fallback typical size for hg LowCmd_

# ----------------- Subscriber -----------------

class ArmSdkPrinter:
    def __init__(self, print_every: int = 10, dump_all: bool = False):
        self.print_every = max(1, int(print_every))
        self.dump_all = dump_all
        self.count = 0
        self.enable_index = 29  # classic "weight/enable" slot

    def cb(self, msg: LowCmd_):
        self.count += 1

        n = _len_motor_cmd(msg)
        if self.enable_index >= n:
            self.enable_index = n - 1  # keep safe

        # read "enable/weight" value at enable_index
        en_node, en_style = _motor_node(msg, self.enable_index)
        enable_q = _get_field(en_node, en_style, "q", 0.0)

        # read waist yaw
        wy = 0.0
        if kWaistYaw < n:
            w_node, w_style = _motor_node(msg, kWaistYaw)
            wy = _get_field(w_node, w_style, "q", 0.0)

        # read arms compactly
        arms_q = []
        for j in ARM_JOINTS:
            if j >= n:
                arms_q.append(None)
                continue
            node, style = _motor_node(msg, j)
            q = _get_field(node, style, "q", None)
            arms_q.append(q)

        if (self.count % self.print_every) == 0:
            print("\n[arm_sdk] msg #%d" % self.count)
            print(f"  motor_cmd size: {n} | enable_index: {self.enable_index} | enable(weight)= {enable_q:.3f}")
            print(f"  WaistYaw.q = {wy:.3f} rad")
            labels = [
                "L ShPitch","L ShRoll","L ShYaw","L ElbPitch","L ElbRoll",
                "R ShPitch","R ShRoll","R ShYaw","R ElbPitch","R ElbRoll"
            ]
            line = []
            for lbl, q in zip(labels, arms_q):
                if q is None:
                    line.append(f"{lbl}=None")
                else:
                    line.append(f"{lbl}={q:+.3f}")
            print("  Arms:", " | ".join(line))

            if self.dump_all:
                # Optional full dump: kp/kd/dq/tau for arm joints
                for lbl, j in zip(labels, ARM_JOINTS):
                    if j >= n: 
                        continue
                    node, style = _motor_node(msg, j)
                    dq  = _get_field(node, style, "dq",  None)
                    kp  = _get_field(node, style, "kp",  None)
                    kd  = _get_field(node, style, "kd",  None)
                    tau = _get_field(node, style, "tau", None)
                    print(f"    {lbl}: dq={dq} kp={kp} kd={kd} tau={tau}")

# ----------------- Main -----------------

def main():
    ap = argparse.ArgumentParser(description="Dummy subscriber that prints rt/arm_sdk (LowCmd_)")
    ap.add_argument("--iface",  default="lo", help="DDS interface (default: lo)")
    ap.add_argument("--domain", type=int, default=1, help="DDS domain id (default: 1)")
    ap.add_argument("--print-every", type=int, default=10, help="Print each N messages (default: 10)")
    ap.add_argument("--dump-all", action="store_true", help="Also print dq/kp/kd/tau for arms")
    args = ap.parse_args()

    print(f"[DDS] DOMAIN_ID={args.domain} INTERFACE={args.iface}")
    ChannelFactoryInitialize(args.domain, args.iface)

    printer = ArmSdkPrinter(print_every=args.print_every, dump_all=args.dump_all)
    sub = ChannelSubscriber(TOPIC_ARM_SDK, LowCmd_)
    sub.Init(printer.cb, 50)

    # polite SIGINT handling
    running = True
    def on_sigint(sig, frame):
        nonlocal running
        running = False
        print("\n[INTERRUPT] Exiting…")
    signal.signal(signal.SIGINT, on_sigint)

    # keep alive
    try:
        while running:
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()
