#!/usr/bin/env python3
"""
loco_rpc_server_bridge.py — RPC server for G1 LOCO + MuJoCo control (stable streaming with smooth LockedStanding)

Adds:
- Smooth 2s blend from current pose → LockedStanding pose (fsm=4), including gain ramp.
"""

import os, json, time, argparse, traceback, math, threading

# DDS core
from unitree_sdk2py.core.channel import (
    ChannelSubscriber, ChannelPublisher, ChannelFactoryInitialize
)
from unitree_sdk2py.core.channel_name import GetServerChannelName, ChannelType
from unitree_sdk2py.utils.thread import RecurrentThread
from unitree_sdk2py.utils.crc import CRC

# RPC IDL (API)
from unitree_sdk2py.idl.unitree_api.msg.dds_ import Request_         as Request
from unitree_sdk2py.idl.unitree_api.msg.dds_ import Response_        as Response
from unitree_sdk2py.idl.unitree_api.msg.dds_ import ResponseHeader_  as ResponseHeader
from unitree_sdk2py.idl.unitree_api.msg.dds_ import ResponseStatus_  as ResponseStatus
from unitree_sdk2py.idl.unitree_api.msg.dds_ import RequestIdentity_ as RequestIdentity

# Low-level state/cmd IDL (HG/G1)
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_ as LowCmd      # IDL CLASS TYPE for topic
from unitree_sdk2py.idl.default            import unitree_hg_msg_dds__LowCmd_ as LowCmd_default  # FACTORY

# LOCO API IDs
from unitree_sdk2py.g1.loco.g1_loco_api import (
    LOCO_SERVICE_NAME,
    ROBOT_API_ID_LOCO_SET_FSM_ID,
    ROBOT_API_ID_LOCO_SET_BALANCE_MODE,
    ROBOT_API_ID_LOCO_SET_STAND_HEIGHT,
    ROBOT_API_ID_LOCO_SET_VELOCITY,
    ROBOT_API_ID_LOCO_SET_ARM_TASK,
)

# -------------------- Robot model (29 DOF used) --------------------
class G1JointIndex:
    LeftHipPitch = 0
    LeftHipRoll  = 1
    LeftHipYaw   = 2
    LeftKnee     = 3
    LeftAnklePitch = 4
    LeftAnkleRoll  = 5
    RightHipPitch = 6
    RightHipRoll  = 7
    RightHipYaw   = 8
    RightKnee     = 9
    RightAnklePitch = 10
    RightAnkleRoll  = 11
    WaistYaw   = 12
    WaistRoll  = 13
    WaistPitch = 14
    LeftShoulderPitch = 15
    LeftShoulderRoll  = 16
    LeftShoulderYaw   = 17
    LeftElbow         = 18
    LeftWristRoll     = 19
    LeftWristPitch    = 20
    LeftWristYaw      = 21
    RightShoulderPitch = 22
    RightShoulderRoll  = 23
    RightShoulderYaw   = 24
    RightElbow         = 25
    RightWristRoll     = 26
    RightWristPitch    = 27
    RightWristYaw      = 28

CONTROLLED_DOF = 29    # we drive first 29 indices; message has 35
TOPIC_LOWCMD   = "rt/lowcmd"
_crc = CRC()

# Default soft gains (used as baseline)
Kp_DEFAULT_29 = [
    60, 60, 60, 100, 40, 40,
    60, 60, 60, 100, 40, 40,
    60, 40, 40,
    40, 40, 40, 40, 40, 40, 40,
    40, 40, 40, 40, 40, 40, 40
]
Kd_DEFAULT_29 = [
    1, 1, 1, 2, 1, 1,
    1, 1, 1, 2, 1, 1,
    1, 1, 1,
    1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1
]

# -------------------- LowCmd helpers --------------------
MOTOR_SIZE = 35                  # fixed in HG IDL
ENABLE_INDEX = 29 if MOTOR_SIZE > 29 else MOTOR_SIZE - 1

def _pad(arr, N, fill=0.0):
    v = list(arr)
    if len(v) < N: v += [fill]*(N - len(v))
    else: v = v[:N]
    return v

def _make_lowcmd(q_targets_29, kp_29, kd_29, tau_scalar=0.0, mode_pr=0, mode_machine=0):
    """Build a LowCmd using default factory (correct arrays) — no CRC yet."""
    cmd = LowCmd_default()
    N = len(cmd.motor_cmd)

    q_targets = _pad(q_targets_29, N, 0.0)
    if isinstance(kp_29, (list, tuple)):
        kp_vec = _pad(kp_29, N, 0.0)
    else:
        kp_vec = [float(kp_29)]*N
    if isinstance(kd_29, (list, tuple)):
        kd_vec = _pad(kd_29, N, 0.0)
    else:
        kd_vec = [float(kd_29)]*N

    cmd.mode_pr = int(mode_pr)
    cmd.mode_machine = int(mode_machine)
    for i in range(N):
        m = cmd.motor_cmd[i]
        m.mode = 1
        m.q    = float(q_targets[i])
        m.dq   = 0.0
        m.kp   = float(kp_vec[i])
        m.kd   = float(kd_vec[i])
        m.tau  = float(tau_scalar)
    return cmd

def _capture_q(lowstate, dof=CONTROLLED_DOF):
    if lowstate is None:
        return [0.0]*dof
    return [float(lowstate.motor_state[i].q) for i in range(dof)]

# -------------------- Response builder --------------------
def build_response(req: Request, code: int, text: str) -> Response:
    # ids
    try:
        rid   = int(req.header.identity.id)
        apiid = int(req.header.identity.api_id)
    except Exception:
        rid, apiid = -1, -1

    # identity
    try:
        ident = RequestIdentity(rid, apiid)
    except Exception:
        ident = RequestIdentity()
        try: ident.id = rid
        except Exception: pass
        try: ident.api_id = apiid
        except Exception: pass

    # status (positional code)
    try:
        stat = ResponseStatus(int(code))
    except Exception:
        stat = ResponseStatus(int(code))
    try:
        setattr(stat, "message", str(text))
    except Exception:
        pass

    # header
    try:
        hdr = ResponseHeader(ident, stat)
    except Exception:
        hdr = ResponseHeader()
        try: hdr.identity = ident
        except Exception: pass
        try: hdr.status = stat
        except Exception: pass

    # response
    try:
        rsp = Response(hdr, str(text), bytes())
    except Exception:
        rsp = Response()
        try: rsp.header = hdr
        except Exception: pass
        try: rsp.data = str(text)
        except Exception: pass
        try: rsp.binary = bytes()
        except Exception: pass

    rsp.serialize()
    return rsp

def smoothstep(a: float) -> float:
    """Cubic smoothstep in [0,1]."""
    a = 0.0 if a < 0.0 else 1.0 if a > 1.0 else a
    return a*a*(3.0 - 2.0*a)

# -------------------- Server --------------------
class LocoRpcServerBridge:
    def __init__(self, service_name: str, domain: int, iface: str):
        self.service_name = service_name
        self.domain = domain
        self.iface = iface

        self.server_req_name = GetServerChannelName(self.service_name, ChannelType.RECV)
        self.server_rsp_name = GetServerChannelName(self.service_name, ChannelType.SEND)

        ChannelFactoryInitialize(self.domain, self.iface)

        # RX: lowstate (for capture-on-entry)
        self._last_lowstate = None
        self.sub_lowstate = ChannelSubscriber("rt/lowstate", LowState_)
        self.sub_lowstate.Init(lambda msg: setattr(self, "_last_lowstate", msg), 50)

        # RPC channels
        self.sub_req = ChannelSubscriber(self.server_req_name, Request)
        self.pub_rsp = ChannelPublisher(self.server_rsp_name, Response)
        self.pub_rsp.Init()

        # LowCmd publisher: IDL class type on the topic
        self.pub_lowcmd = ChannelPublisher(TOPIC_LOWCMD, LowCmd)
        self.pub_lowcmd.Init()

        # Stream state
        self._stream_lock = threading.Lock()
        self._stream_cmd  = None     # LowCmd_default instance re-sent each tick

        # DAMP warm-up state
        self._damp_active = False
        self._damp_end_t  = 0.0
        self._damp_kp     = 0.0
        self._damp_kd     = 0.0
        self._damp_qt     = None

        # Pose blend state (for LockedStanding)
        self._blend_active = False
        self._blend_t0     = 0.0
        self._blend_t1     = 0.0
        self._blend_q0     = None     # start pose (captured)
        self._blend_q1     = None     # target pose
        self._blend_kp0    = 20.0     # start gains (softer)
        self._blend_kd0    = 2.0
        self._blend_kp1    = None     # final gains vector (per joint)
        self._blend_kd1    = None

        # Stream thread aligned to sim dt
        SIM_DT = float(os.getenv("SIM_DT", "0.002"))  # 500 Hz default
        self._stream_thread = RecurrentThread(interval=SIM_DT, target=self._stream_tick, name="lowcmd_stream")
        self._stream_thread.Start()

        # Start RPC listener
        self.sub_req.Init(self._on_request, 64)

        print("[LOCO RPC] Server ready")
        print(f"  DOMAIN={self.domain} IFACE={self.iface}")
        print(f"  RECV: {self.server_req_name}")
        print(f"  SEND: {self.server_rsp_name}")
        print(f"  LOWCMD PUB: {TOPIC_LOWCMD}\n")

    # ---------- STREAM LOOP ----------
    def _stream_tick(self):
        cmd = None
        now = time.time()

        with self._stream_lock:
            cmd = self._stream_cmd

            # DAMP warm-up (gain ramp only, target is fixed at captured qt)
            if self._damp_active and cmd is not None:
                duration = max(1e-3, self._damp_end_t - (self._damp_end_t - 0.3))
                t_left   = max(0.0, self._damp_end_t - now)
                alpha    = 1.0 - (t_left / duration)
                if alpha >= 1.0:
                    self._damp_active = False
                    alpha = 1.0
                use_kp = self._damp_kp * alpha
                use_kd = self._damp_kd * alpha
                N = len(cmd.motor_cmd)
                qt = self._damp_qt if self._damp_qt is not None else [0.0]*CONTROLLED_DOF
                qt_full = _pad(qt, N, 0.0)
                for i in range(N):
                    m = cmd.motor_cmd[i]
                    m.mode = 1
                    m.q    = float(qt_full[i])
                    m.dq   = 0.0
                    m.kp   = float(use_kp)
                    m.kd   = float(use_kd)
                    m.tau  = 0.0

            # LockedStanding pose blend (positions + gains ramp)
            if self._blend_active and cmd is not None:
                if now >= self._blend_t1:
                    # finalize to exact target & final gains, then disable blend
                    N  = len(cmd.motor_cmd)
                    q1 = _pad(self._blend_q1, N, 0.0)
                    kp1= _pad(self._blend_kp1, N, 0.0)
                    kd1= _pad(self._blend_kd1, N, 0.0)
                    for i in range(N):
                        m = cmd.motor_cmd[i]
                        m.mode = 1
                        m.q    = float(q1[i])
                        m.dq   = 0.0
                        m.kp   = float(kp1[i])
                        m.kd   = float(kd1[i])
                        m.tau  = 0.0
                    self._blend_active = False
                else:
                    # interpolate
                    a = (now - self._blend_t0) / (self._blend_t1 - self._blend_t0)
                    a = smoothstep(a)
                    N  = len(cmd.motor_cmd)
                    q0 = _pad(self._blend_q0, N, 0.0)
                    q1 = _pad(self._blend_q1, N, 0.0)
                    kp1= _pad(self._blend_kp1, N, 0.0)
                    kd1= _pad(self._blend_kd1, N, 0.0)
                    kp0= float(self._blend_kp0)
                    kd0= float(self._blend_kd0)
                    for i in range(N):
                        m = cmd.motor_cmd[i]
                        m.mode = 1
                        m.q    = (1.0 - a)*q0[i] + a*q1[i]
                        m.dq   = 0.0
                        # gains ramp per joint from scalar → per-joint
                        m.kp   = (1.0 - a)*kp0 + a*kp1[i]
                        m.kd   = (1.0 - a)*kd0 + a*kd1[i]
                        m.tau  = 0.0

        # Publish (outside lock)
        if cmd is not None:
            try:
                cmd.crc = _crc.Crc(cmd)
                self.pub_lowcmd.Write(cmd)
            except Exception:
                pass

    def _set_stream_cmd(self, cmd, cancel_damp=False, cancel_blend=False):
        with self._stream_lock:
            self._stream_cmd = cmd
            if cancel_damp:
                self._damp_active = False
            if cancel_blend:
                self._blend_active = False

    # ---------- ACTIONS ----------
    def action_zero_torque(self):
        q = [0.0]*CONTROLLED_DOF
        cmd = _make_lowcmd(q, 0.0, 0.0, 0.0, mode_pr=0, mode_machine=0)
        self._set_stream_cmd(cmd, cancel_damp=True, cancel_blend=True)

    def action_damp_hold(self, kp=12.0, kd=6.0, warmup_s=0.3):
        qt = _capture_q(self._last_lowstate, CONTROLLED_DOF)
        base = _make_lowcmd(qt, 0.0, 0.0, 0.0, mode_pr=0, mode_machine=0)
        with self._stream_lock:
            self._stream_cmd = base
            self._blend_active = False     # cancel pose blend if any
            self._damp_active  = True
            self._damp_kp = float(kp)
            self._damp_kd = float(kd)
            self._damp_qt = qt[:]
            self._damp_end_t = time.time() + float(warmup_s)

    def action_locked_standing(self, duration_s: float = 2.0):
        # Target pose (L-shaped elbows, rest to 0)
        q1 = [0.0]*CONTROLLED_DOF
        q1[G1JointIndex.LeftElbow]  = -math.pi/2.0
        q1[G1JointIndex.RightElbow] = -math.pi/2.0

        # Final rigid gains per joint
        kp1 = Kp_DEFAULT_29[:]
        kd1 = Kd_DEFAULT_29[:]
        for j in range(CONTROLLED_DOF):
            if j <= G1JointIndex.WaistPitch:    # legs + waist stronger
                kp1[j] = max(kp1[j], 120.0)
                kd1[j] = max(kd1[j], 3.0)
            else:
                kp1[j] = max(kp1[j], 60.0)
                kd1[j] = max(kd1[j], 2.0)

        # Capture current as start pose (q0) and start gains (softer scalar kp/kd)
        q0 = _capture_q(self._last_lowstate, CONTROLLED_DOF)
        cmd = _make_lowcmd(q0, self._blend_kp0, self._blend_kd0, 0.0, mode_pr=0, mode_machine=0)

        # Arm the blend state
        now = time.time()
        with self._stream_lock:
            self._stream_cmd  = cmd
            self._damp_active = False
            self._blend_active = True
            self._blend_t0 = now
            self._blend_t1 = now + float(max(0.05, duration_s))
            self._blend_q0 = q0[:]
            self._blend_q1 = q1[:]
            self._blend_kp1 = kp1[:]
            self._blend_kd1 = kd1[:]

    def action_running_mode(self):
        print("[RUN] StartWalkingModel() — stub (no motion yet)")

    # ---------- RESPONSES ----------
    def _publish_rsp(self, rsp: Response):
        try:
            self.pub_rsp.Write(rsp, timeout=0.2)
        except Exception:
            print("  [ERR] publish failed (traceback):")
            traceback.print_exc(limit=8)

    # ---------- RPC handler ----------
    def _on_request(self, req: Request):
        try:
            api_id = int(req.header.identity.api_id)
            raw = getattr(req, "parameter", "{}") or "{}"
            try:
                data = json.loads(raw) if isinstance(raw, str) else {}
            except Exception:
                data = {}

            rid = int(getattr(getattr(req, "header", object()), "identity", object()).id)
            print(f"[REQ] id={rid} api_id={api_id} param={data}")

            code, msg = 0, "OK"

            if api_id == ROBOT_API_ID_LOCO_SET_FSM_ID:
                fsm = int(data.get("data", 0))
                print(f"  -> SetFsmId({fsm})")
                if fsm == 0:
                    self.action_zero_torque()
                    msg = "ZeroTorque applied"
                elif fsm == 1:
                    self.action_damp_hold(kp=12.0, kd=6.0, warmup_s=0.3)
                    msg = "Damped hold applied (kp=12, kd=6)"
                elif fsm == 4:
                    # blend time (seconds); tweak here if you want a different duration
                    self.action_locked_standing(duration_s=2.0)
                    msg = "LockedStanding pose blending (2.0s)"
                elif fsm in (801, 500):
                    self.action_running_mode()
                    msg = f"RunningMode stub (fsm={fsm})"
                else:
                    msg = f"FSM {fsm} not implemented"

            elif api_id == ROBOT_API_ID_LOCO_SET_BALANCE_MODE:
                mode = int(data.get("data", 0))
                print(f"  -> SetBalanceMode({mode})")
                msg = f"BalanceMode {mode} (no-op now)"

            elif api_id == ROBOT_API_ID_LOCO_SET_STAND_HEIGHT:
                h = float(data.get("data", 0.0))
                print(f"  -> SetStandHeight({h:.3f})")
                msg = f"StandHeight {h:.3f} (no-op now)"

            elif api_id == ROBOT_API_ID_LOCO_SET_VELOCITY:
                vel = data.get("velocity", [0.0, 0.0, 0.0])
                T   = float(data.get("duration", 1.0))
                vx = float(vel[0]) if len(vel) > 0 else 0.0
                vy = float(vel[1]) if len(vel) > 1 else 0.0
                wz = float(vel[2]) if len(vel) > 2 else 0.0
                print(f"  -> SetVelocity(vx={vx:.3f}, vy={vy:.3f}, w={wz:.3f}, T={T:.2f})")
                msg = f"Velocity {vx:.3f},{vy:.3f},{wz:.3f} T={T:.2f} (no-op now)"

            elif api_id == ROBOT_API_ID_LOCO_SET_ARM_TASK:
                task = int(data.get("data", 0))
                print(f"  -> SetArmTask({task})")
                msg = f"ArmTask {task} (no-op now)"

            else:
                code = 2
                msg  = f"Unknown api_id {api_id}"
                print(f"  -> {msg}")

            rsp = build_response(req, code, msg)
            print(f"  [TX] Response(id={rid}, api_id={api_id}, code={code}, msg={msg})")
            self._publish_rsp(rsp)

        except Exception:
            print("  [CRITICAL] handler exception:")
            traceback.print_exc(limit=8)

# -------------------- main --------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--service", default=os.getenv("LOCO_SERVICE_NAME", LOCO_SERVICE_NAME))
    ap.add_argument("--domain",  type=int, default=int(os.getenv("DOMAIN_ID", "1")))
    ap.add_argument("--iface",   default=os.getenv("INTERFACE", "lo"))
    args = ap.parse_args()

    _ = LocoRpcServerBridge(args.service, args.domain, args.iface)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[LOCO RPC] bye.")

if __name__ == "__main__":
    main()
