#!/usr/bin/env python3
import os
import sys
import time
import tkinter as tk
from tkinter import ttk

from unitree_sdk2py.core.channel import ChannelPublisher, ChannelFactoryInitialize
from unitree_sdk2py.idl.unitree_go.msg.dds_ import WirelessController_

DOMAIN_ID = int(os.getenv("DOMAIN_ID", "1"))
INTERFACE = os.getenv("INTERFACE", "lo")
TOPIC = "rt/wirelesscontroller"

# Bit positions (must match UnitreeSdk2Bridge.key_map)
KEY_IDX = {
    "R1": 0, "L1": 1, "start": 2, "select": 3,
    "R2": 4, "L2": 5, "F1": 6, "F2": 7,
    "A": 8, "B": 9, "X": 10, "Y": 11,
    "up": 12, "right": 13, "down": 14, "left": 15,
}

PUBLISH_HZ = 50.0
DT_MS = int(1000.0 / PUBLISH_HZ)

def clamp(x, lo=-1.0, hi=1.0): return max(lo, min(hi, x))

class JoyPad(ttk.Frame):
    """A 2D circular joystick: drag the knob; outputs x,y in [-1,1]."""
    def __init__(self, master, label="Stick", radius=90, knob_r=14, **kwargs):
        super().__init__(master, **kwargs)
        self.radius = radius
        self.knob_r = knob_r
        self.size = 2 * (radius + 6)
        self.center = self.size // 2
        self.value = [0.0, 0.0]  # x,y ∈ [-1, 1]
        self.dragging = False

        ttk.Label(self, text=label).pack(anchor="w")
        self.canvas = tk.Canvas(self, width=self.size, height=self.size, bg="#f7f7f8", highlightthickness=0)
        self.canvas.pack()
        # ring + axes
        self.canvas.create_oval(self.center - radius, self.center - radius,
                                self.center + radius, self.center + radius,
                                outline="#c6c7cc", width=2)
        self.canvas.create_line(self.center, self.center - radius, self.center, self.center + radius, fill="#e0e0e0")
        self.canvas.create_line(self.center - radius, self.center, self.center + radius, self.center, fill="#e0e0e0")
        # knob
        self.knob = self.canvas.create_oval(self.center - knob_r, self.center - knob_r,
                                            self.center + knob_r, self.center + knob_r,
                                            outline="#6b7280", width=2, fill="#ffffff")

        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

    def _set_knob(self, x, y):
        r = self.knob_r
        self.canvas.coords(self.knob, x - r, y - r, x + r, y + r)

    def _canvas_to_val(self, px, py):
        # map pixel to [-1,1] with circle clamp
        dx = px - self.center
        dy = py - self.center
        # invert y (up positive)
        vy = -dy / self.radius
        vx = dx / self.radius
        # clamp to unit circle
        mag = (vx*vx + vy*vy) ** 0.5
        if mag > 1.0 and mag > 0:
            vx, vy = vx / mag, vy / mag
        return clamp(vx), clamp(vy)

    def _val_to_canvas(self, vx, vy):
        # map value in [-1,1] to pixel; invert y back
        px = self.center + vx * self.radius
        py = self.center - vy * self.radius
        return px, py

    def _on_press(self, e):
        self.dragging = True
        vx, vy = self._canvas_to_val(e.x, e.y)
        self.value = [vx, vy]
        px, py = self._val_to_canvas(vx, vy)
        self._set_knob(px, py)

    def _on_drag(self, e):
        if not self.dragging: return
        vx, vy = self._canvas_to_val(e.x, e.y)
        self.value = [vx, vy]
        px, py = self._val_to_canvas(vx, vy)
        self._set_knob(px, py)

    def _on_release(self, _e):
        self.dragging = False
        # spring to center
        self.set_value(0.0, 0.0)

    def get_value(self):
        return self.value[0], self.value[1]

    def set_value(self, vx, vy):
        vx, vy = clamp(vx), clamp(vy)
        self.value = [vx, vy]
        px, py = self._val_to_canvas(vx, vy)
        self._set_knob(px, py)

class WirelessControllerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Unitree Wireless Controller (GUI pad)")
        self.root.geometry("760x500")

        # DDS: adjust ONLY ChannelFactoryInitialize behavior
        if len(sys.argv) == 1:
            # No arguments: use default internal values
            ChannelFactoryInitialize()
        else:
            # With arguments:
            #   python3 script.py lo 0  -> net_if="lo", domain=0
            #   python3 script.py lo    -> net_if="lo", domain = DOMAIN_ID (from env)
            net_if = sys.argv[1]
            if len(sys.argv) >= 3:
                try:
                    domain = int(sys.argv[2])
                except ValueError:
                    domain = DOMAIN_ID
            else:
                domain = DOMAIN_ID
            ChannelFactoryInitialize(domain, net_if)

        self.pub = ChannelPublisher(TOPIC, WirelessController_)
        self.pub.Init()
        try:
            self.msg = WirelessController_(lx=0.0, ly=0.0, rx=0.0, ry=0.0, keys=0)
        except TypeError:
            self.msg = WirelessController_(0.0, 0.0, 0.0, 0.0, 0)

        # UI
        top = ttk.Frame(root, padding=10)
        top.pack(fill="both", expand=True)

        pads = ttk.Frame(top)
        pads.grid(row=0, column=0, sticky="nsew", padx=5)
        self.left = JoyPad(pads, "Left Stick (lx, ly)")
        self.left.grid(row=0, column=0, padx=8, pady=8)
        self.right = JoyPad(pads, "Right Stick (rx, ry)")
        self.right.grid(row=0, column=1, padx=8, pady=8)

        # Buttons
        btns = ttk.LabelFrame(top, text="Buttons (momentary)")
        btns.grid(row=1, column=0, sticky="w", padx=5, pady=5)

        self.buttons = {name: tk.BooleanVar(value=False) for name in KEY_IDX}
        def mkbtn(parent, name, r, c):
            ttk.Button(parent, text=name, width=6,
                       command=lambda n=name: self._pulse(n)).grid(row=r, column=c, padx=3, pady=3)

        mkbtn(btns, "A", 0, 0); mkbtn(btns, "B", 0, 1); mkbtn(btns, "X", 0, 2); mkbtn(btns, "Y", 0, 3)
        mkbtn(btns, "L1",1,0);  mkbtn(btns, "R1",1,1); mkbtn(btns, "L2",1,2); mkbtn(btns, "R2",1,3)
        mkbtn(btns, "start",2,0); mkbtn(btns, "select",2,1); mkbtn(btns, "F1",2,2); mkbtn(btns, "F2",2,3)
        mkbtn(btns, "up",3,1);   mkbtn(btns, "left",4,0); mkbtn(btns, "down",4,1); mkbtn(btns, "right",4,2)

        util = ttk.Frame(top)
        util.grid(row=2, column=0, sticky="w", padx=5, pady=5)
        ttk.Button(util, text="Center Sticks", command=self._center).grid(row=0, column=0, padx=5)
        self.label = ttk.Label(util, text="keys=0x0000 | lx=+0.00 ly=+0.00 rx=+0.00 ry=+0.00")
        self.label.grid(row=0, column=1, padx=8)

        # Keyboard bindings (optional)
        self._bind_keys()

        # publisher loop
        self._tick()

    def _bind_keys(self):
        r = self.root.bind
        r("0", lambda e: self._center())
        # left stick
        r("a", lambda e: self._nudge(self.left, +(-0.2), 0))
        r("d", lambda e: self._nudge(self.left, +(0.2), 0))
        r("w", lambda e: self._nudge(self.left, 0, +(0.2)))
        r("s", lambda e: self._nudge(self.left, 0, +(-0.2)))
        # right stick
        r("j", lambda e: self._nudge(self.right, +(-0.2), 0))
        r("l", lambda e: self._nudge(self.right, +(0.2), 0))
        r("i", lambda e: self._nudge(self.right, 0, +(0.2)))
        r("k", lambda e: self._nudge(self.right, 0, +(-0.2)))
        # buttons
        for key, name in [("z","A"),("x","B"),("c","X"),("v","Y"),("q","L1"),("e","R1")]:
            r(key, lambda e, n=name: self._pulse(n))
        r("<space>", lambda e: self._pulse("select"))
        r("<Return>", lambda e: self._pulse("start"))
        r("A", lambda e: self._pulse("L2"))  # Shift+a
        r("D", lambda e: self._pulse("R2"))  # Shift+d
        r("<Up>",    lambda e: self._pulse("up"))
        r("<Down>",  lambda e: self._pulse("down"))
        r("<Left>",  lambda e: self._pulse("left"))
        r("<Right>", lambda e: self._pulse("right"))

    def _nudge(self, pad: JoyPad, dx, dy):
        x, y = pad.get_value()
        pad.set_value(x+dx, y+dy)

    def _pulse(self, name, ms=120):
        if name not in self.buttons: return
        self.buttons[name].set(True)
        self.root.after(ms, lambda: self.buttons[name].set(False))

    def _center(self):
        self.left.set_value(0.0, 0.0)
        self.right.set_value(0.0, 0.0)

    def _key_mask(self):
        mask = 0
        for name, idx in KEY_IDX.items():
            if self.buttons.get(name, tk.BooleanVar()).get():
                mask |= (1 << idx)
        return mask

    def _tick(self):
        # read pads
        lx, ly = self.left.get_value()
        rx, ry = self.right.get_value()
        keys = self._key_mask()

        # send
        self.msg.lx, self.msg.ly, self.msg.rx, self.msg.ry = float(lx), float(ly), float(rx), float(ry)
        self.msg.keys = int(keys)
        self.pub.Write(self.msg)

        # label
        self.label.config(text=f"keys=0x{keys:04X} | lx={lx:+.2f} ly={ly:+.2f} rx={rx:+.2f} ry={ry:+.2f}")

        self.root.after(DT_MS, self._tick)

def main():
    root = tk.Tk()
    app = WirelessControllerGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
