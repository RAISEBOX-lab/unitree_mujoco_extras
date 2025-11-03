#!/usr/bin/env python3
"""
lowcmd_base_relay.py
--------------------
Identity relay to help A/B test: is the *relay itself* changing behavior?
This script simply listens to a LowCmd stream (default: rt/lowcmd_base) and republishes
the *same* message to another topic (default: rt/lowcmd).

Defaults match your current AI-base split wiring:
  IN  : rt/lowcmd_base
  OUT : rt/lowcmd

You can enable a 'recompute CRC' mode if you want to test whether CRC differences matter,
but by default the relay forwards the message *as-is* (no field edits).

Usage
-----
python3 lowcmd_base_relay.py --domain 1 --iface lo \
  --in rt/lowcmd_base --out rt/lowcmd \
  [--recrc] [--echo]

Args
----
--recrc : recompute CRC before publish (disabled by default to keep the message byte-identical aside from DDS headers)
--echo  : print simple RX/TX rate stats every second
"""
import os, time, argparse, traceback, zlib
from typing import Optional

from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelPublisher, ChannelFactoryInitialize
from unitree_sdk2py.utils.crc import CRC

from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_   as LowCmd

CRC_CALC = CRC()

class LowCmdRelay:
    def __init__(self, topic_in: str, topic_out: str, recompute_crc: bool = False, echo: bool = False):
        self.topic_in = topic_in
        self.topic_out = topic_out
        self.recompute_crc = bool(recompute_crc)
        self.echo = bool(echo)

        self.pub: Optional[ChannelPublisher] = None
        self.sub: Optional[ChannelSubscriber] = None

        self._rx_count = 0
        self._tx_count = 0
        self._t0 = time.time()

    def _maybe_echo(self):
        if not self.echo:
            return
        now = time.time()
        if now - self._t0 >= 1.0:
            print(f"[relay] rx={self._rx_count}/s  tx={self._tx_count}/s  (in='{self.topic_in}', out='{self.topic_out}')")
            self._rx_count = 0
            self._tx_count = 0
            self._t0 = now

    def cb(self, msg: LowCmd):
        self._rx_count += 1
        try:
            out = msg  # identity forward (no copy)
            if self.recompute_crc:
                try:
                    out.crc = CRC_CALC.Crc(out)
                except Exception:
                    pass
            self.pub.Write(out)
            self._tx_count += 1
        except Exception:
            traceback.print_exc(limit=6)
        finally:
            self._maybe_echo()

    def init(self, domain: int, iface: str):
        print(f"[relay] DOMAIN_ID={domain} INTERFACE={iface}")
        print(f"[relay] IN  : {self.topic_in}")
        print(f"[relay] OUT : {self.topic_out}")
        print(f"[relay] recompute CRC: {self.recompute_crc}  echo: {self.echo}")

        ChannelFactoryInitialize(domain, iface)
        self.pub = ChannelPublisher(self.topic_out, LowCmd); self.pub.Init()
        self.sub = ChannelSubscriber(self.topic_in, LowCmd); self.sub.Init(self.cb, 400)

    def spin(self):
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\n[relay] bye.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", type=int, default=int(os.getenv("DOMAIN_ID", "1")))
    ap.add_argument("--iface",  default=os.getenv("INTERFACE", "lo"))
    ap.add_argument("--in",     dest="topic_in",  default="rt/lowcmd_base")
    ap.add_argument("--out",    dest="topic_out", default="rt/lowcmd")
    ap.add_argument("--recrc",  action="store_true", help="recompute CRC before publishing")
    ap.add_argument("--echo",   action="store_true", help="print rx/tx rates each second")
    args = ap.parse_args()

    node = LowCmdRelay(args.topic_in, args.topic_out, args.recrc, args.echo)
    node.init(args.domain, args.iface)
    node.spin()

if __name__ == "__main__":
    main()
