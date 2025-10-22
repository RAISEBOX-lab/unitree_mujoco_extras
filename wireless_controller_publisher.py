#!/usr/bin/env python3
import curses
import time
import os
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelFactoryInitialize
from unitree_sdk2py.idl.unitree_go.msg.dds_ import WirelessController_

# --- DDS settings (match your sim) ---
DOMAIN_ID = int(os.getenv("DOMAIN_ID", "1"))
INTERFACE = os.getenv("INTERFACE", "lo")
TOPIC_WIRELESS_CONTROLLER = "rt/wirelesscontroller"

# Bit positions used by the bridge (must match UnitreeSdk2Bridge.key_map order)
KEY_IDX = {
    "R1": 0, "L1": 1, "start": 2, "select": 3,
    "R2": 4, "L2": 5, "F1": 6, "F2": 7,
    "A": 8, "B": 9, "X": 10, "Y": 11,
    "up": 12, "right": 13, "down": 14, "left": 15,
}

def clamp(x, a=-1.0, b=1.0): return max(a, min(b, x))

def main(stdscr):
    curses.cbreak()
    stdscr.nodelay(True)
    stdscr.keypad(True)
    curses.noecho()
    stdscr.clear()
    stdscr.addstr(0, 0, "Terminal Joystick → publishing rt/wirelesscontroller")
    stdscr.addstr(1, 0, "WASD=Left stick | IJKL=Right stick | Arrows=D-pad | Z/X/C/V=A/B/X/Y | Q/E=L1/R1 | Shift+A/D=L2/R2 | Enter=Start | Space=Select | 0=center sticks | Esc=quit")

    ChannelFactoryInitialize(DOMAIN_ID, INTERFACE)
    pub = ChannelPublisher(TOPIC_WIRELESS_CONTROLLER, WirelessController_)
    pub.Init()

    # Create message with zeros (constructor requires fields)
    try:
        msg = WirelessController_(lx=0.0, ly=0.0, rx=0.0, ry=0.0, keys=0)
    except TypeError:
        # Some bindings only accept positionals
        msg = WirelessController_(0.0, 0.0, 0.0, 0.0, 0)

    # Axes state
    lx = ly = rx = ry = 0.0
    step = 0.25
    decay = 0.10  # drift toward 0 each tick

    # Buttons/D-pad state
    key_state = {k: 0 for k in KEY_IDX}

    hz = 50.0
    dt = 1.0 / hz
    last = time.time()

    try:
        while True:
            ch = stdscr.getch()
            if ch != curses.ERR:
                if ch in (27,):  # ESC
                    break
                if ch == ord('0'):
                    lx = ly = rx = ry = 0.0

                # left stick
                elif ch in (ord('a'),): lx -= step
                elif ch in (ord('d'),): lx += step
                elif ch in (ord('w'),): ly += step
                elif ch in (ord('s'),): ly -= step

                # right stick
                elif ch in (ord('j'),): rx -= step
                elif ch in (ord('l'),): rx += step
                elif ch in (ord('i'),): ry += step
                elif ch in (ord('k'),): ry -= step

                # buttons
                elif ch in (ord('z'),): key_state["A"]      = 1
                elif ch in (ord('x'),): key_state["B"]      = 1
                elif ch in (ord('c'),): key_state["X"]      = 1
                elif ch in (ord('v'),): key_state["Y"]      = 1
                elif ch in (ord('q'),): key_state["L1"]     = 1
                elif ch in (ord('e'),): key_state["R1"]     = 1
                elif ch in (ord(' '),): key_state["select"] = 1
                elif ch in (10, 13):    key_state["start"]  = 1

                # “triggers” (digital here, use Shift+A/D just to keep A/D for stick)
                elif ch == ord('A'): key_state["L2"] = 1
                elif ch == ord('D'): key_state["R2"] = 1

                # dpad
                elif ch == curses.KEY_UP:    key_state["up"]    = 1
                elif ch == curses.KEY_RIGHT: key_state["right"] = 1
                elif ch == curses.KEY_DOWN:  key_state["down"]  = 1
                elif ch == curses.KEY_LEFT:  key_state["left"]  = 1

            # clamp axes
            lx, ly, rx, ry = map(clamp, (lx, ly, rx, ry))

            # decay toward 0
            for name in ("lx","ly","rx","ry"):
                v = locals()[name]
                locals()[name] = 0.0 if abs(v) < 1e-3 else v * (1.0 - decay)

            # build key bitmask
            key_bits = 0
            for name, idx in KEY_IDX.items():
                if key_state[name]:
                    key_bits |= (1 << idx)

            # fill & publish
            msg.lx, msg.ly, msg.rx, msg.ry = float(lx), float(ly), float(rx), float(ry)
            msg.keys = int(key_bits)
            pub.Write(msg)

            # UI
            stdscr.addstr(3, 0, f"keys=0x{key_bits:04X}  lx={lx:+.2f} ly={ly:+.2f} rx={rx:+.2f} ry={ry:+.2f}      ")
            stdscr.refresh()

            # reset momentary buttons so they don’t stick
            for name in ("A","B","X","Y","L1","R1","L2","R2","start","select","up","right","down","left"):
                key_state[name] = 0

            # pacing
            now = time.time()
            sleep = dt - (now - last)
            if sleep > 0:
                time.sleep(sleep)
            last = now
    finally:
        curses.nocbreak()
        stdscr.keypad(False)
        curses.echo()
        curses.endwin()

if __name__ == "__main__":
    curses.wrapper(main)
