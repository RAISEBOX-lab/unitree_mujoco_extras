#!/usr/bin/env python3
"""
loco_rpc_server_bridge_v3_ai_base_split.py

LOCO RPC server with AI base split:
- AI walking (FSM 500/801) → publishes to rt/lowcmd_base
- Other actions (0 Zero, 1 DampHold, 4 LockedStanding) → publish directly to rt/lowcmd

Pair it with the arm overlay bridge (arm_sdk_bridge_overlay_v5.py), which merges arms onto
the AI baseline and publishes the final single LowCmd.

Environment overrides:
  DOMAIN_ID, INTERFACE, POLICY_CONFIG, POLICY_RATE, SIM_DT
"""
import os, json, time, argparse, traceback, math, threading
from pathlib import Path

import numpy as np
import torch, yaml

from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelPublisher, ChannelFactoryInitialize
from unitree_sdk2py.core.channel_name import GetServerChannelName, ChannelType
from unitree_sdk2py.utils.thread import RecurrentThread
from unitree_sdk2py.utils.crc import CRC

from unitree_sdk2py.idl.unitree_api.msg.dds_ import Request_ as Request
from unitree_sdk2py.idl.unitree_api.msg.dds_ import Response_ as Response
from unitree_sdk2py.idl.unitree_api.msg.dds_ import ResponseHeader_ as ResponseHeader
from unitree_sdk2py.idl.unitree_api.msg.dds_ import ResponseStatus_ as ResponseStatus
from unitree_sdk2py.idl.unitree_api.msg.dds_ import RequestIdentity_ as RequestIdentity

from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_ as LowCmd
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_ as LowCmd_default

from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

from unitree_sdk2py.g1.loco.g1_loco_api import (
    LOCO_SERVICE_NAME,
    ROBOT_API_ID_LOCO_SET_FSM_ID,
    ROBOT_API_ID_LOCO_SET_BALANCE_MODE,
    ROBOT_API_ID_LOCO_SET_STAND_HEIGHT,
    ROBOT_API_ID_LOCO_SET_VELOCITY,
    ROBOT_API_ID_LOCO_SET_ARM_TASK,
)

# Topics
TOPIC_LOWCMD      = "rt/lowcmd"
TOPIC_LOWCMD_BASE = "rt/lowcmd_base"
TOPIC_LOWSTATE    = "rt/lowstate"

# Constants / gains
CONTROLLED_DOF = 29
MOTOR_SIZE     = 35
ENABLE_INDEX   = 29 if MOTOR_SIZE > 29 else MOTOR_SIZE-1
CRC_CALC       = CRC()

Kp_DEFAULT_29 = [60,60,60,100,40,40, 60,60,60,100,40,40, 60,40,40, 40,40,40,40,40,40,40, 40,40,40,40,40,40,40]
Kd_DEFAULT_29 = [1,1,1,2,1,1, 1,1,1,2,1,1, 1,1,1, 1,1,1,1,1,1,1, 1,1,1,1,1,1,1]

def _pad(arr, N, fill=0.0):
    v = list(arr)
    if len(v) < N: v += [fill]*(N - len(v))
    else: v = v[:N]
    return v

def _capture_q(lowstate, dof=CONTROLLED_DOF):
    if lowstate is None:
        return [0.0]*dof
    return [float(lowstate.motor_state[i].q) for i in range(dof)]

def smoothstep(a: float) -> float:
    a = 0.0 if a < 0.0 else 1.0 if a > 1.0 else a
    return a*a*(3.0 - 2.0*a)

def get_gravity_orientation(quaternion: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = quaternion
    g = np.zeros(3, dtype=np.float32)
    g[0] = 2 * (-qz * qx + qw * qy)
    g[1] = -2 * (qz * qy + qw * qx)
    g[2] = 1 - 2 * (qw * qw + qz * qz)
    return g

def load_policy(policy_path: str, device: torch.device):
    try:
        pol = torch.jit.load(policy_path, map_location=device)
        pol.eval()
        return pol
    except Exception:
        pass
    obj = torch.load(policy_path, map_location=device)
    if hasattr(obj, "eval"):
        obj.eval()
        return obj
    if isinstance(obj, dict):
        for k in ("policy","model","actor"):
            if k in obj and hasattr(obj[k], "eval"):
                obj[k].eval()
                return obj[k]
    raise RuntimeError("Unsupported policy format")

class PolicyRunner:
    def __init__(self, server, cfg_path: str, rate_hz: float):
        self.server = server
        self.rate_hz = float(rate_hz); self.inner_dt = 1.0/self.rate_hz
        with open(cfg_path, "r") as f: cfg = yaml.safe_load(f)

        self.policy_path        = cfg["policy_path"]
        self.kps                = np.array(cfg["kps"], dtype=np.float32)
        self.kds                = np.array(cfg["kds"], dtype=np.float32)
        self.q0                 = np.array(cfg["default_angles"], dtype=np.float32)
        self.ang_vel_scale      = float(cfg["ang_vel_scale"])
        self.dof_pos_scale      = float(cfg["dof_pos_scale"])
        self.dof_vel_scale      = float(cfg["dof_vel_scale"])
        self.action_scale       = float(cfg["action_scale"])
        self.cmd_scale          = np.array(cfg["cmd_scale"], dtype=np.float32)
        self.num_actions        = int(cfg["num_actions"])
        self.num_obs            = int(cfg["num_obs"])
        self.cmd_vec            = np.array(cfg["cmd_init"], dtype=np.float32)
        self.control_decimation = int(cfg["control_decimation"])
        self.simulation_dt      = float(cfg["simulation_dt"])

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = load_policy(self.policy_path, self.device)

        self._quat  = np.array([1.0,0.0,0.0,0.0], dtype=np.float32)
        self._omega = np.array([0.0,0.0,0.0], dtype=np.float32)
        self._imu_lock = threading.Lock()

        # Try multiple sport topics if necessary in your environment
        try:
            self.sub_sport = ChannelSubscriber("rt/sportmodestate", SportModeState_)
            self.sub_sport.Init(self._on_sport, 50)
        except Exception:
            pass

        self.obs = np.zeros(self.num_obs, dtype=np.float32)
        self.action = np.zeros(self.num_actions, dtype=np.float32)
        self.target_q = self.q0.copy()
        self.ctr = 0; self.period = 0.8
        self._thr = None; self._stop = threading.Event()

    def _on_sport(self, msg: SportModeState_):
        imu = getattr(msg, "imu_state", None)
        if imu is not None:
            q = getattr(imu, "quaternion", [1,0,0,0])
            g = getattr(imu, "gyroscope",  [0,0,0])
            with self._imu_lock:
                self._quat[:]  = np.array([q[0],q[1],q[2],q[3]], dtype=np.float32)
                self._omega[:] = np.array([g[0],g[1],g[2]], dtype=np.float32)

    def start(self):
        if self._thr and self._thr.is_alive():
            return
        self._stop.clear()
        warm = LowCmd_default()
        for i in range(min(self.num_actions, len(warm.motor_cmd))):
            m = warm.motor_cmd[i]
            m.q  = float(self.q0[i]); m.dq = 0.0
            m.kp = float(self.kps[i]) if np.ndim(self.kps) else float(self.kps)
            m.kd = float(self.kds[i]) if np.ndim(self.kds) else float(self.kds)
            m.tau= 0.0
        t_end = time.time() + 0.7
        while time.time() < t_end and not self._stop.is_set():
            self.server._set_stream_cmd(warm, cancel_damp=True, cancel_blend=True)
            time.sleep(0.01)
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()
        print("[AI] PolicyRunner started.")

    def stop(self):
        self._stop.set()
        if self._thr:
            self._thr.join(timeout=1.0)
        self._thr = None
        print("[AI] PolicyRunner stopped.")

    def _run(self):
        try:
            while not self._stop.is_set():
                t0 = time.time()
                low = self.server._last_lowstate
                q = dq = None
                if low is not None:
                    n = min(self.num_actions, len(low.motor_state))
                    q  = np.asarray([float(low.motor_state[i].q)  for i in range(n)], dtype=np.float32)
                    dq = np.asarray([float(low.motor_state[i].dq) for i in range(n)], dtype=np.float32)

                with self._imu_lock:
                    quat = self._quat.copy(); omega = self._omega.copy()

                if q is not None and dq is not None and (self.ctr % self.control_decimation == 0):
                    gravity = get_gravity_orientation(quat)
                    omega_s = omega * self.ang_vel_scale
                    qj = (q - self.q0) * self.dof_pos_scale
                    dqj= (dq)          * self.dof_vel_scale
                    t = self.ctr * self.simulation_dt
                    phase = (t % self.period) / self.period
                    sinp, cosp = math.sin(2.0*math.pi*phase), math.cos(2.0*math.pi*phase)
                    self.obs[0:3] = omega_s
                    self.obs[3:6] = gravity
                    self.obs[6:9] = self.cmd_vec * self.cmd_scale
                    na = self.num_actions
                    self.obs[9:9+na] = qj[:na]
                    self.obs[9+na:9+2*na] = dqj[:na]
                    self.obs[9+2*na:9+3*na] = self.action[:na]
                    self.obs[9+3*na:9+3*na+2] = np.array([sinp, cosp], dtype=np.float32)
                    with torch.no_grad():
                        out = self.policy(torch.from_numpy(self.obs).to(self.device).unsqueeze(0))
                        if isinstance(out, (tuple,list)): out = out[0]
                        self.action = out.detach().cpu().numpy().squeeze().astype(np.float32)
                    self.target_q = self.action * self.action_scale + self.q0

                msg = LowCmd_default()
                motors = msg.motor_cmd
                N = min(self.num_actions, len(motors))
                tgt = self.q0 if q is None else self.target_q
                for i in range(N):
                    m = motors[i]
                    m.q = float(tgt[i]); m.dq = 0.0
                    m.kp = float(self.kps[i]) if np.ndim(self.kps) else float(self.kps)
                    m.kd = float(self.kds[i]) if np.ndim(self.kds) else float(self.kds)
                    m.tau= 0.0
                for i in range(N, len(motors)):
                    mi = motors[i]; mi.q=0.0; mi.dq=0.0; mi.kp=0.0; mi.kd=0.0; mi.tau=0.0

                self.server._set_stream_cmd(msg, cancel_damp=True, cancel_blend=True)
                self.ctr += 1
                dt = self.inner_dt - (time.time()-t0)
                if dt > 0: time.sleep(dt)
        except Exception:
            print("[AI] PolicyRunner loop exception:")
            traceback.print_exc(limit=8)

class LocoRpcServerBridge:
    def __init__(self, service_name: str, domain: int, iface: str, policy_cfg: str = None, policy_rate: float = 400.0):
        self.service_name = service_name
        self.domain = domain
        self.iface = iface
        self.policy_cfg = policy_cfg
        self.policy_rate = policy_rate

        self.server_req_name = GetServerChannelName(self.service_name, ChannelType.RECV)
        self.server_rsp_name = GetServerChannelName(self.service_name, ChannelType.SEND)

        ChannelFactoryInitialize(self.domain, self.iface)

        self._last_lowstate = None
        self.sub_lowstate = ChannelSubscriber(TOPIC_LOWSTATE, LowState_)
        self.sub_lowstate.Init(lambda msg: setattr(self, "_last_lowstate", msg), 50)

        self.sub_req = ChannelSubscriber(self.server_req_name, Request)
        self.pub_rsp = ChannelPublisher(self.server_rsp_name, Response); self.pub_rsp.Init()

        # Two pubs: final and base
        self.pub_lowcmd      = ChannelPublisher(TOPIC_LOWCMD, LowCmd);      self.pub_lowcmd.Init()
        self.pub_lowcmd_base = ChannelPublisher(TOPIC_LOWCMD_BASE, LowCmd); self.pub_lowcmd_base.Init()

        # Stream state
        self._stream_lock = threading.Lock()
        self._stream_cmd  = None
        self._publish_to_base = False  # route switch

        # Damping warmup and pose blend
        self._damp_active=False; self._damp_end_t=0.0; self._damp_kp=0.0; self._damp_kd=0.0; self._damp_qt=None
        self._blend_active=False; self._blend_t0=0.0; self._blend_t1=0.0
        self._blend_q0=None; self._blend_q1=None; self._blend_kp0=20.0; self._blend_kd0=2.0; self._blend_kp1=None; self._blend_kd1=None

        # Policy
        self._policy_runner = None

        SIM_DT = float(os.getenv("SIM_DT", "0.002"))
        self._stream_thread = RecurrentThread(interval=SIM_DT, target=self._stream_tick, name="lowcmd_stream")
        self._stream_thread.Start()

        self.sub_req.Init(self._on_request, 64)

        print("[LOCO RPC] Server ready (AI base split)")
        print(f"  DOMAIN={self.domain} IFACE={self.iface}")
        print(f"  RECV: {self.server_req_name}")
        print(f"  SEND: {self.server_rsp_name}")
        print(f"  PUB final: {TOPIC_LOWCMD}")
        print(f"  PUB base : {TOPIC_LOWCMD_BASE}")
        if self.policy_cfg:
            print(f"  AI policy: {self.policy_cfg} @ {self.policy_rate} Hz")
        else:
            print(f"  AI policy: (disabled)")
        print()

    def _set_stream_cmd(self, cmd, cancel_damp=False, cancel_blend=False):
        with self._stream_lock:
            self._stream_cmd = cmd
            if cancel_damp: self._damp_active=False
            if cancel_blend: self._blend_active=False

    def _stream_tick(self):
        cmd = None; now = time.time()
        with self._stream_lock:
            cmd = self._stream_cmd

            # Damped warmup
            if self._damp_active and cmd is not None:
                duration = 0.3  # fixed warm span
                t_left   = max(0.0, self._damp_end_t - now)
                alpha    = 1.0 - (t_left / max(1e-3, duration))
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
                    m.mode = 1; m.q = float(qt_full[i]); m.dq = 0.0
                    m.kp = float(use_kp); m.kd = float(use_kd); m.tau = 0.0

            # Blend
            if self._blend_active and cmd is not None:
                if now >= self._blend_t1:
                    N  = len(cmd.motor_cmd)
                    q1 = _pad(self._blend_q1, N, 0.0)
                    kp1= _pad(self._blend_kp1, N, 0.0)
                    kd1= _pad(self._blend_kd1, N, 0.0)
                    for i in range(N):
                        m = cmd.motor_cmd[i]
                        m.mode = 1; m.q = float(q1[i]); m.dq = 0.0
                        m.kp = float(kp1[i]); m.kd = float(kd1[i]); m.tau = 0.0
                    self._blend_active = False
                else:
                    a = smoothstep((now - self._blend_t0)/(self._blend_t1 - self._blend_t0))
                    N  = len(cmd.motor_cmd)
                    q0 = _pad(self._blend_q0, N, 0.0)
                    q1 = _pad(self._blend_q1, N, 0.0)
                    kp1= _pad(self._blend_kp1, N, 0.0)
                    kd1= _pad(self._blend_kd1, N, 0.0)
                    kp0= float(self._blend_kp0); kd0=float(self._blend_kd0)
                    for i in range(N):
                        m = cmd.motor_cmd[i]
                        m.mode = 1
                        m.q = (1.0 - a)*q0[i] + a*q1[i]; m.dq = 0.0
                        m.kp = (1.0 - a)*kp0 + a*kp1[i]
                        m.kd = (1.0 - a)*kd0 + a*kd1[i]
                        m.tau = 0.0

        if cmd is not None:
            try:
                cmd.crc = CRC_CALC.Crc(cmd)
                if self._publish_to_base:
                    self.pub_lowcmd_base.Write(cmd)
                else:
                    self.pub_lowcmd.Write(cmd)
            except Exception:
                pass

    def _ensure_policy(self):
        if self._policy_runner is None:
            if not self.policy_cfg:
                raise RuntimeError("AI policy requested but --policy_config not provided.")
            self._policy_runner = PolicyRunner(self, self.policy_cfg, self.policy_rate)
        return self._policy_runner

    def _stop_policy(self):
        if self._policy_runner is not None:
            self._policy_runner.stop()

    # -------- Actions --------
    def action_zero_torque(self):
        self._stop_policy()
        self._publish_to_base = False
        msg = LowCmd_default()
        for i in range(len(msg.motor_cmd)):
            m = msg.motor_cmd[i]
            m.mode = 1; m.q = 0.0; m.dq = 0.0; m.kp = 0.0; m.kd = 0.0; m.tau = 0.0
        self._set_stream_cmd(msg, cancel_damp=True, cancel_blend=True)

    def action_damp_hold(self, kp=12.0, kd=6.0, warmup_s=0.3):
        self._stop_policy()
        self._publish_to_base = False
        qt = _capture_q(self._last_lowstate, CONTROLLED_DOF)
        base = LowCmd_default()
        self._set_stream_cmd(base, cancel_damp=False, cancel_blend=True)
        with self._stream_lock:
            self._damp_active = True
            self._damp_kp = float(kp); self._damp_kd = float(kd)
            self._damp_qt = qt[:]; self._damp_end_t = time.time() + float(warmup_s)

    def action_locked_standing(self, duration_s: float = 2.0):
        self._stop_policy()
        self._publish_to_base = False
        q1 = [0.0]*CONTROLLED_DOF
        q1[18] = -math.pi/2.0
        q1[25] = -math.pi/2.0
        kp1 = Kp_DEFAULT_29[:]; kd1 = Kd_DEFAULT_29[:]
        for j in range(CONTROLLED_DOF):
            if j <= 14: kp1[j] = max(kp1[j], 120.0); kd1[j] = max(kd1[j], 3.0)
            else:       kp1[j] = max(kp1[j], 60.0);  kd1[j] = max(kd1[j], 2.0)
        q0 = _capture_q(self._last_lowstate, CONTROLLED_DOF)
        base = LowCmd_default()
        now = time.time()
        with self._stream_lock:
            self._stream_cmd = base
            self._damp_active = False
            self._blend_active = True
            self._blend_t0 = now
            self._blend_t1 = now + float(max(0.05, duration_s))
            self._blend_q0 = q0[:]
            self._blend_q1 = q1[:]
            self._blend_kp1 = kp1[:]
            self._blend_kd1 = kd1[:]

    def action_running_mode(self):
        pr = self._ensure_policy()
        pr.start()
        self._publish_to_base = True

    # -------- RPC --------
    def _publish_rsp(self, rsp: Response):
        try:
            self.pub_rsp.Write(rsp, timeout=0.2)
        except Exception:
            traceback.print_exc(limit=8)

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
                    self.action_zero_torque(); msg = "ZeroTorque"
                elif fsm == 1:
                    self.action_damp_hold(12.0, 6.0, 0.3); msg = "DampedHold"
                elif fsm == 4:
                    self.action_locked_standing(2.0); msg = "LockedStanding"
                elif fsm in (500, 801):
                    try:
                        self.action_running_mode(); msg = f"AI RunningMode (fsm={fsm})"
                    except Exception as e:
                        code = 2; msg = f"AI start failed: {e}"
                else:
                    msg = f"FSM {fsm} not implemented"

            elif api_id == ROBOT_API_ID_LOCO_SET_BALANCE_MODE:
                mode = int(data.get("data", 0)); msg = f"BalanceMode {mode} (no-op)"

            elif api_id == ROBOT_API_ID_LOCO_SET_STAND_HEIGHT:
                h = float(data.get("data", 0.0)); msg = f"StandHeight {h:.3f} (no-op)"

            elif api_id == ROBOT_API_ID_LOCO_SET_VELOCITY:
                vel = data.get("velocity", [0.0,0.0,0.0]); T=float(data.get("duration",1.0))
                vx=float(vel[0]) if len(vel)>0 else 0.0; vy=float(vel[1]) if len(vel)>1 else 0.0; wz=float(vel[2]) if len(vel)>2 else 0.0
                print(f"  -> SetVelocity(vx={vx:.3f}, vy={vy:.3f}, w={wz:.3f}, T={T:.2f})")
                msg=f"Velocity {vx:.3f},{vy:.3f},{wz:.3f} T={T:.2f} (no-op)"

            elif api_id == ROBOT_API_ID_LOCO_SET_ARM_TASK:
                task = int(data.get("data", 0)); msg=f"ArmTask {task} (no-op)"

            else:
                code = 2; msg = f"Unknown api_id {api_id}"

            rsp = build_response(req, code, msg)
            print(f"  [TX] Response(id={rid}, api_id={api_id}, code={code}, msg={msg})")
            self._publish_rsp(rsp)

        except Exception:
            print("  [CRITICAL] handler exception:")
            traceback.print_exc(limit=8)

def build_response(req: Request, code: int, text: str) -> Response:
    try: rid   = int(req.header.identity.id); apiid = int(req.header.identity.api_id)
    except Exception: rid, apiid = -1, -1
    try: ident = RequestIdentity(rid, apiid)
    except Exception:
        ident = RequestIdentity()
        try: ident.id = rid
        except Exception: pass
        try: ident.api_id = apiid
        except Exception: pass
    try: stat = ResponseStatus(int(code))
    except Exception:
        stat = ResponseStatus(int(code))
    try: setattr(stat, "message", str(text))
    except Exception: pass
    try: hdr = ResponseHeader(ident, stat)
    except Exception:
        hdr = ResponseHeader()
        try: hdr.identity = ident
        except Exception: pass
        try: hdr.status = stat
        except Exception: pass
    try: rsp = Response(hdr, str(text), bytes())
    except Exception:
        rsp = Response()
        try: rsp.header = hdr
        except Exception: pass
        try: rsp.data = str(text)
        except Exception: pass
        try: rsp.binary = bytes()
        except Exception: pass
    rsp.serialize(); return rsp

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--service", default=os.getenv("LOCO_SERVICE_NAME", LOCO_SERVICE_NAME))
    ap.add_argument("--domain",  type=int, default=int(os.getenv("DOMAIN_ID", "1")))
    ap.add_argument("--iface",   default=os.getenv("INTERFACE", "lo"))
    ap.add_argument("--policy_config", default=os.getenv("POLICY_CONFIG", ""))
    ap.add_argument("--policy_rate", type=float, default=float(os.getenv("POLICY_RATE", "400")))
    args = ap.parse_args()

    policy_cfg = args.policy_config if args.policy_config else None
    _ = LocoRpcServerBridge(args.service, args.domain, args.iface, policy_cfg, args.policy_rate)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[LOCO RPC] bye.")

if __name__ == "__main__":
    main()
