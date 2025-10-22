#!/usr/bin/env python3
import os
import tkinter as tk
from tkinter import ttk
import threading
import time

from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelFactoryInitialize
from unitree_sdk2py.idl.unitree_go.msg.dds_ import WirelessController_

DOMAIN_ID = int(os.getenv("DOMAIN_ID", "1"))
INTERFACE = os.getenv("INTERFACE", "lo")
TOPIC = "rt/wirelesscontroller"

KEY_NAMES = [
    "R1","L1","start","select","R2","L2","F1","F2",
    "A","B","X","Y","up","right","down","left"
]

def clamp(x, lo=-1.0, hi=1.0): return max(lo, min(hi, x))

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
        py = self.center - vy * self.radius
        return px, py

    def set_value(self, vx, vy):
        vx, vy = clamp(vx), clamp(vy)
        px, py = self._val_to_canvas(vx, vy)
        r = self.knob_r
        self.canvas.coords(self.knob, px - r, py - r, px + r, py + r)

class WirelessControllerMonitor:
    def __init__(self, root):
        self.root = root
        self.root.title("Wireless Controller Monitor (GUI)")
        self.root.geometry("780x520")

        # shared state from DDS callback
        self.latest = {"lx":0.0, "ly":0.0, "rx":0.0, "ry":0.0, "keys":0}
        self.lock = threading.Lock()

        # DDS
        ChannelFactoryInitialize(DOMAIN_ID, INTERFACE)
        sub = ChannelSubscriber(TOPIC, WirelessController_)
        sub.Init(self._cb, 10)

        # UI
        top = ttk.Frame(root, padding=10)
        top.pack(fill="both", expand=True)

        pads = ttk.Frame(top)
        pads.grid(row=0, column=0, sticky="nsew", padx=5)
        self.left = JoyPadViewer(pads, "Left Stick (lx, ly)")
        self.left.grid(row=0, column=0, padx=8, pady=8)
        self.right = JoyPadViewer(pads, "Right Stick (rx, ry)")
        self.right.grid(row=0, column=1, padx=8, pady=8)

        lights = ttk.LabelFrame(top, text="Buttons")
        lights.grid(row=1, column=0, sticky="w", padx=5, pady=5)

        # lights (labels colored when pressed)
        self.btn_vars = {}
        self.btn_labels = {}
        grid_names = [
            ("A",0,0),("B",0,1),("X",0,2),("Y",0,3),
            ("L1",1,0),("R1",1,1),("L2",1,2),("R2",1,3),
            ("start",2,0),("select",2,1),("F1",2,2),("F2",2,3),
            ("up",3,1),("left",4,0),("down",4,1),("right",4,2)
        ]
        for name,r,c in grid_names:
            v = tk.BooleanVar(value=False)
            self.btn_vars[name] = v
            lbl = tk.Label(lights, text=name, width=7, relief="groove", bd=1, bg="#eeeeee")
            lbl.grid(row=r, column=c, padx=3, pady=3)
            self.btn_labels[name] = lbl

        self.label = ttk.Label(top, text="keys=0x0000 | lx=+0.00 ly=+0.00 rx=+0.00 ry=+0.00")
        self.label.grid(row=2, column=0, sticky="w", padx=8, pady=8)

        # periodic UI update
        self._tick()

    def _cb(self, msg: WirelessController_):
        with self.lock:
            try:
                self.latest["lx"] = float(msg.lx)
                self.latest["ly"] = float(msg.ly)
                self.latest["rx"] = float(msg.rx)
                self.latest["ry"] = float(msg.ry)
                self.latest["keys"] = int(msg.keys)
            except Exception:
                pass

    def _tick(self):
        with self.lock:
            lx = self.latest["lx"]; ly = self.latest["ly"]
            rx = self.latest["rx"]; ry = self.latest["ry"]
            keys = self.latest["keys"]

        # update pads
        self.left.set_value(lx, ly)
        self.right.set_value(rx, ry)

        # update lights
        for i, name in enumerate(KEY_NAMES):
            on = ((keys >> i) & 1) == 1
            self.btn_vars[name] = on
            bg = "#90cdf4" if on else "#eeeeee"
            if name in self.btn_labels:
                self.btn_labels[name].configure(bg=bg)

        self.label.config(text=f"keys=0x{keys:04X} | lx={lx:+.2f} ly={ly:+.2f} rx={rx:+.2f} ry={ry:+.2f}")

        self.root.after(40, self._tick)  # ~25 Hz UI refresh

def main():
    root = tk.Tk()
    app = WirelessControllerMonitor(root)
    root.mainloop()

if __name__ == "__main__":
    main()
