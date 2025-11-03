#!/usr/bin/env python3
import os, time, struct, importlib

# Same DDS init pattern as your other tools
from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelFactoryInitialize

# Read robot type from your existing config module
try:
    import config
    ROBOT = getattr(config, "ROBOT", "g1")
except Exception:
    ROBOT = os.getenv("ROBOT", "g1")

DOMAIN_ID = int(os.getenv("DOMAIN_ID", "1"))
INTERFACE = os.getenv("INTERFACE", "lo")
TOPIC      = "rt/lowstate"

# Dynamically import the correct LowState_ type
if str(ROBOT).lower() == "g1":
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_  # HUMANOID (G1)
else:
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_  # GO/Go2/etc.

_last = None

def _cb(msg: LowState_):
    global _last
    _last = msg

def _f32(slice_like):
    # Works whether slice is list[int] or bytes
    b = bytes(slice_like) if not isinstance(slice_like, (bytes, bytearray)) else slice_like
    return struct.unpack("f", b)[0]

def main():
    ChannelFactoryInitialize(DOMAIN_ID, INTERFACE)
    sub = ChannelSubscriber(TOPIC, LowState_)
    sub.Init(_cb, 10)

    print(f"[watch] Subscribed to {TOPIC}, ROBOT={ROBOT}, DOMAIN_ID={DOMAIN_ID}, IFACE={INTERFACE}")
    while True:
        if _last is not None:
            w = _last.wireless_remote
            if len(w) >= 24:
                keys = int(w[2]) | (int(w[3]) << 8)
                lx = _f32(w[4:8])
                rx = _f32(w[8:12])
                ry = -_f32(w[12:16])   # we stored -ry
                ly = -_f32(w[20:24])   # we stored -ly
                print(f"keys=0x{keys:04X}  lx={lx:+.2f} ly={ly:+.2f} rx={rx:+.2f} ry={ry:+.2f}")
        time.sleep(0.10)

if __name__ == "__main__":
    main()
