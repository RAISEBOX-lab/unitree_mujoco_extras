#!/usr/bin/env python3
import os
import time
from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelFactoryInitialize
from unitree_sdk2py.idl.unitree_go.msg.dds_ import WirelessController_

DOMAIN_ID = int(os.getenv("DOMAIN_ID", "1"))
INTERFACE = os.getenv("INTERFACE", "lo")
TOPIC_WIRELESS_CONTROLLER = "rt/wirelesscontroller"

KEY_NAMES = [
    "R1","L1","start","select","R2","L2","F1","F2",
    "A","B","X","Y","up","right","down","left"
]

def decode_keys(mask: int):
    pressed = [name for i, name in enumerate(KEY_NAMES) if (mask >> i) & 1]
    return pressed

def cb(msg: WirelessController_):
    # Print one line summary
    pressed = decode_keys(int(msg.keys))
    print(f"keys=0x{int(msg.keys):04X} pressed={pressed} | "
          f"lx={msg.lx:+.2f} ly={msg.ly:+.2f} rx={msg.rx:+.2f} ry={msg.ry:+.2f}")

if __name__ == "__main__":
    ChannelFactoryInitialize(DOMAIN_ID, INTERFACE)
    sub = ChannelSubscriber(TOPIC_WIRELESS_CONTROLLER, WirelessController_)
    sub.Init(cb, 10)
    print(f"Subscribed to {TOPIC_WIRELESS_CONTROLLER} on DOMAIN_ID={DOMAIN_ID} IFACE={INTERFACE}")
    try:
        while True:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
