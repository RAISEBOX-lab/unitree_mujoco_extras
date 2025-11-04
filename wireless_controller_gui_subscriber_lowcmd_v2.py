#!/usr/bin/env python3
import os
import sys
import time
import struct
import threading
import tkinter as tk
from tkinter import ttk

from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelFactoryInitialize

# --- Robot/IDL selection (match your setup) ---
try:
    import config
    ROBOT = getattr(config, "ROBOT", "g1")
except Exception:
    ROBOT = os.getenv("ROBOT", "g1")

if str(ROBOT).lower() == "g1":
    # Humanoid G1
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
else:
    # GO / Go2
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_

# --- Config & topic ---
DOMAIN_ID = int(os.getenv("DOMAIN_ID", "1"))
INTERFACE = os.getenv("INTERFACE", "lo")
TOPIC = "rt/lowstate"

# Bit layout must match your wireless mapping
KEY_NAMES = [
    "R1","L1","start","select","R2","L2","F1","F2",
    "A","B","X","Y","up","right","down","left"
]
KEY_INDEX = {name: i for i, name in enumerate(KEY_NAMES)}

def _f32(slice_like):
    """Unpack one float32 from a slice of 4 bytes (list[int] or bytes)."""
    b = bytes(slice_like) if not isinstance(slice_like, (bytes, bytearray)) else slice_like
    return struct.unpack("f", b)[0]

def clamp(x, lo=-1.0, hi=1.0): return max(lo, min(hi, x))

# --- shared state updated from DDS callback ---
state_lock = threading.Lock()
state = {"lx":0.0, "ly":0.0, "rx":0.0, "ry":0.0, "keys":0, "last_ts":0.0}

def dds_callback(msg: LowState_):
    """Read controller from low_state.wireless_remote and update GUI state."""
    try:
        w = msg.wireless_remote
        if len(w) < 24:
            return
        # keys: little-endian at bytes [2],[3]
        keys = int(w[2]) | (int(w[3]) << 8)
        # axes packing done by the bridge:
        # [4:8]   =  LX
        # [8:12]  =  RX
        # [12:16] = -RY  (so invert to show user RY)
        # [20:24] = -LY  (so invert to show user LY)
        lx = _f32(w[4:8])
        rx = _f32(w[8:12])
        ry = -_f32(w[12:16])
        ly = -_f32(w[20:24])
        with state_lock:
            state["lx"] = float(lx)
            state["ly"] = float(ly)
            state["rx"] = float(rx)
            state["ry"] = float(ry)
            state["keys"] = int(keys)
            state["last_ts"] = time.time()
    except Exception:
        # be resilient to any unexpected payload shape
        pass

class JoyPadViewer(ttk.Frame):
    """Read-only 2D pad that shows (x,y) by knob position."""
    def __init__(self, master, label="Stick", radius=90, knob_r=14, **kwargs):
        super().__init__(master, **kwargs)
        self.radius = radius
        self.knob_r = knob_r
        self.size = 2 * (radius + 6)
        self.center = self.size // 2

        ttk.Label(self, text=label).pack(anchor="w")
        self.canvas = tk.Canvas(self, width=self.size, height=self.size, bg="#f7f7f8", highlightthickness=0)
        self.canvas.pack()
        self.canvas.create_oval(self.center - radius, self.center - radius,
                                self.center + radius, self.center + radius,
                                outline="#c6c7cc", width=2)
        self.canvas.create_line(self.center, self.center - radius, self.center, self.center + radius, fill="#e0e0e0")
        self.canvas.create_line(self.center - radius, self.center, self.center + radius, self.center, fill="#e0e0e0")
        self.knob = self.canvas.create_oval(0,0,0,0, outline="#6b7280", width=2, fill="#ffffff")
        self.set_value(0.0, 0.0)

    def _val_to_canvas(self, vx, vy):
        px = self.center + vx * self.radius
        py = self.center - vy * self.radius  # invert Y so +up on GUI
        return px, py

    def set_value(self, vx, vy):
        vx, vy = clamp(vx), clamp(vy)
        px, py = self._val_to_canvas(vx, vy)
        r = self.knob_r
        self.canvas.coords(self.knob, px - r, py - r, px + r, py + r)

class WirelessControllerMonitor:
    def __init__(self, root):
        self.root = root
        self.root.title("LowState Wireless Monitor (rt/lowstate)")
        self.root.geometry("840x560")
        self.root.minsize(800, 520)

        # DDS init & subscription
        if len(sys.argv) == 1:
            # No CLI arguments: use default internal values
            ChannelFactoryInitialize()
        else:
            # With arguments:
            #   python3 script.py lo 0  -> net_if = "lo", domain = 0
            #   python3 script.py lo    -> net_if = "lo", domain = DOMAIN_ID (from env)
            net_if = sys.argv[1]
            if len(sys.argv) >= 3:
                try:
                    domain = int(sys.argv[2])
                except ValueError:
                    domain = DOMAIN_ID
            else:
                domain = DOMAIN_ID
            ChannelFactoryInitialize(domain, net_if)

        sub = ChannelSubscriber(TOPIC, LowState_)
        sub.Init(dds_callback, 10)

        # UI
        container = ttk.Frame(root, padding=10)
        container.pack(fill="both", expand=True)

        header = ttk.Frame(container)
        header.grid(row=0, column=0, sticky="w", padx=5, pady=(0,6))
        ttk.Label(
            header,
            text=f"ROBOT={ROBOT}  DOMAIN_ID={DOMAIN_ID}  IFACE={INTERFACE}  TOPIC={TOPIC}",
        ).pack(side="left")
        self.heartbeat = tk.Label(header, text="●", font=("Arial", 16))
        self.heartbeat.pack(side="left", padx=10)

        pads = ttk.Frame(container)
        pads.grid(row=1, column=0, sticky="w", padx=5)
        self.left = JoyPadViewer(pads, "Left Stick (lx, ly)")
        self.left.grid(row=0, column=0, padx=8, pady=8)
        self.right = JoyPadViewer(pads, "Right Stick (rx, ry)")
        self.right.grid(row=0, column=1, padx=8, pady=8)

        # Buttons panel – include ALL buttons
        lights = ttk.LabelFrame(container, text="Buttons (green = pressed)")
        lights.grid(row=2, column=0, sticky="w", padx=5, pady=8)

        for r in range(7):
            lights.grid_rowconfigure(r, minsize=36)
        for c in range(13):
            lights.grid_columnconfigure(c, minsize=48)

        def mk(name, r, c):
            lab = tk.Label(lights, text=name, width=7, relief="groove", bd=1, bg="#333333", fg="#dddddd")
            lab.grid(row=r, column=c, padx=4, pady=4, sticky="nsew")
            self.btn_labels[name] = lab

        self.btn_labels = {}
        # Shoulders
        mk("L2", 0, 1);  mk("L1", 0, 2)
        mk("R1", 0, 10); mk("R2", 0, 11)
        # F-keys + Start/Select
        mk("F1", 1, 3);  mk("select", 1, 5); mk("start", 1, 7); mk("F2", 1, 9)
        # D-pad (includes DOWN)
        mk("up", 2, 2);  mk("left", 3, 1); mk("down", 3, 2); mk("right", 3, 3)
        # Face diamond (includes A)
        mk("Y", 2, 10);  mk("X", 3, 9);   mk("A", 3, 10);   mk("B", 3, 11)

        # Readouts
        bottom = ttk.Frame(container)
        bottom.grid(row=3, column=0, sticky="w", padx=8, pady=(8,0))
        self.label = ttk.Label(bottom, text="keys=0x0000 | lx=+0.00 ly=+0.00 rx=+0.00 ry=+0.00")
        self.label.grid(row=0, column=0, sticky="w")
        self.pressed_label = ttk.Label(bottom, text="Pressed: (none)")
        self.pressed_label.grid(row=1, column=0, sticky="w", pady=(4,0))

        self._tick()

    def _tick(self):
        with state_lock:
            lx = state["lx"]; ly = state["ly"]
            rx = state["rx"]; ry = state["ry"]
            keys = state["keys"]; last_ts = state["last_ts"]

        # Sticks
        self.left.set_value(lx, ly)
        self.right.set_value(rx, ry)

        # Buttons: update ALL labels using KEY_NAMES bit map
        pressed_names = []
        for name in KEY_NAMES:
            bit = KEY_INDEX[name]
            pressed = ((keys >> bit) & 1) == 1
            if name in self.btn_labels:
                self.btn_labels[name].configure(bg="#2ecc71" if pressed else "#333333")
            if pressed:
                pressed_names.append(name)

        # Heartbeat (green if message within last 0.5s)
        self.heartbeat.config(fg="#2ecc71" if (time.time() - last_ts) < 0.5 else "#e74c3c")

        # Text readouts
        self.label.config(text=f"keys=0x{keys:04X} | lx={lx:+.2f} ly={ly:+.2f} rx={rx:+.2f} ry={ry:+.2f}")
        self.pressed_label.config(text="Pressed: " + (", ".join(pressed_names) if pressed_names else "(none)"))

        self.root.after(40, self._tick)  # ~25 Hz

def main():
    root = tk.Tk()
    app = WirelessControllerMonitor(root)
    root.mainloop()

if __name__ == "__main__":
    # NOTE: We keep the same behavior pattern here as in the GUI:
    # - No args -> ChannelFactoryInitialize() with defaults
    # - With args -> ChannelFactoryInitialize(domain, net_if)
    if len(sys.argv) == 1:
        ChannelFactoryInitialize()
    else:
        net_if = sys.argv[1]
        if len(sys.argv) >= 3:
            try:
                domain = int(sys.argv[2])
            except ValueError:
                domain = DOMAIN_ID
        else:
            domain = DOMAIN_ID
        ChannelFactoryInitialize(domain, net_if)

    sub = ChannelSubscriber(TOPIC, LowState_)
    sub.Init(dds_callback, 10)
    main()
