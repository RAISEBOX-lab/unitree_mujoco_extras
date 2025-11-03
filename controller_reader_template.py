#!/usr/bin/env python3
# controller_reader.py — detect & print controller presses
import sys
import time
import struct
import argparse
from dataclasses import dataclass

from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelFactoryInitialize
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_

# --------------------------- Parsing helpers ---------------------------

@dataclass
class Sticks:
    Lx: float = 0.0
    Ly: float = 0.0
    Rx: float = 0.0
    Ry: float = 0.0

@dataclass
class Buttons:
    R1: int = 0
    R2: int = 0
    L1: int = 0
    L2: int = 0
    A: int = 0
    B: int = 0
    X: int = 0
    Y: int = 0
    Start: int = 0
    Select: int = 0

class RemoteControllerParser:
    """
    Parses wireless controller data from LowState_.wireless_remote (bytes-like).
    Adjust OFFSETS/BITS below if your mapping differs.
    """
    OFFSETS = {
        "Lx": (4, 8),
        "Rx": (8, 12),
        "Ry": (12, 16),
        "Ly": (20, 24),
    }
    BUTTON_BYTE_IDX_1 = 2  # data1
    BUTTON_BYTE_IDX_2 = 3  # data2

    # data1 bits
    BIT_R1 = 0
    BIT_L1 = 1
    BIT_START = 2
    BIT_SELECT = 3
    BIT_R2 = 4
    BIT_L2 = 5
    # data2 bits
    BIT_A = 0
    BIT_B = 1
    BIT_X = 2
    BIT_Y = 3

    def __init__(self) -> None:
        self.sticks = Sticks()
        self.buttons = Buttons()

    @staticmethod
    def _u8(b):
        return b if isinstance(b, int) else int(b)

    def parse(self, remote_data) -> None:
        if remote_data is None:
            return
        if not isinstance(remote_data, (bytes, bytearray)):
            try:
                remote_data = bytes(remote_data)
            except Exception:
                return

        # Sticks
        for name, (a, b) in self.OFFSETS.items():
            if len(remote_data) >= b:
                setattr(self.sticks, name, float(struct.unpack_from("<f", remote_data, a)[0]))

        # Buttons
        if len(remote_data) > max(self.BUTTON_BYTE_IDX_1, self.BUTTON_BYTE_IDX_2):
            d1 = self._u8(remote_data[self.BUTTON_BYTE_IDX_1])
            d2 = self._u8(remote_data[self.BUTTON_BYTE_IDX_2])

            self.buttons.R1 = (d1 >> self.BIT_R1) & 1
            self.buttons.L1 = (d1 >> self.BIT_L1) & 1
            self.buttons.Start = (d1 >> self.BIT_START) & 1
            self.buttons.Select = (d1 >> self.BIT_SELECT) & 1
            self.buttons.R2 = (d1 >> self.BIT_R2) & 1
            self.buttons.L2 = (d1 >> self.BIT_L2) & 1

            self.buttons.A = (d2 >> self.BIT_A) & 1
            self.buttons.B = (d2 >> self.BIT_B) & 1
            self.buttons.X = (d2 >> self.BIT_X) & 1
            self.buttons.Y = (d2 >> self.BIT_Y) & 1

# --------------------------- Reader / Events ---------------------------

class ControllerReader:
    """Subscribes to lowstate and prints button edge events; optional stick debug."""
    def __init__(self, debug: bool = False) -> None:
        self.parser = RemoteControllerParser()
        self.prev_buttons = Buttons()
        self.debug = debug
        self._last_dbg_print = 0.0
        self._last_stick_sample = Sticks()

    def init(self) -> None:
        #self.sub = ChannelSubscriber("rt/lf/lowstate", LowState_)
        self.sub = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub.Init(self._on_low_state, 10)
        print("[INFO] Subscribed to 'rt/lf/lowstate'")

    def _on_low_state(self, msg: LowState_) -> None:
        self.parser.parse(msg.wireless_remote)
        self._report_button_edges()

        if self.debug:
            self._maybe_print_sticks()

    def _report_button_edges(self) -> None:
        curr = self.parser.buttons
        prev = self.prev_buttons

        def edge(name):
            c = getattr(curr, name)
            p = getattr(prev, name)
            if c != p:
                state = "PRESSED" if c else "released"
                print(f"[BTN] {name}: {state}")

        for name in ("R1", "R2", "L1", "L2", "A", "B", "X", "Y", "Start", "Select"):
            edge(name)

        self.prev_buttons = Buttons(**curr.__dict__)

    def _maybe_print_sticks(self) -> None:
        now = time.time()
        if now - self._last_dbg_print < 0.25:
            return
        s = self.parser.sticks
        print(f"[STK] Lx={s.Lx:+.2f} Ly={s.Ly:+.2f} Rx={s.Rx:+.2f} Ry={s.Ry:+.2f}", end="\r", flush=True)
        self._last_dbg_print = now
        self._last_stick_sample = Sticks(**s.__dict__)

    def run(self) -> None:
        print("\n[READY] Listening for controller events (press/release).")
        print("[INFO] Use --debug to print stick values. Ctrl+C to exit.\n")
        try:
            while True:
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("\n[EXIT] Bye.")

# --------------------------- Main ---------------------------

def main():
    ap = argparse.ArgumentParser(description="Controller press detector (read-only).")
    ap.add_argument("networkInterface", help="Network interface for DDS (e.g., enp2s0)")
    ap.add_argument("--debug", action="store_true", help="Print stick values at ~4 Hz")
    args = ap.parse_args()

    print('=' * 60)
    print('  Controller Reader: prints button press/release events')
    print('=' * 60)
    input("\nWARNING: Ensure it’s safe. Press Enter to continue...\n")

    print(f"[INIT] Initializing DDS on: {args.networkInterface}")
    ChannelFactoryInitialize(1, args.networkInterface)

    app = ControllerReader(debug=args.debug)
    app.init()
    app.run()

if __name__ == "__main__":
    main()
