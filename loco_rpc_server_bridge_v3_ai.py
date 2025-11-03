#!/usr/bin/env python3
"""
loco_rpc_server_bridge_v3_ai.py — RPC server for G1 LOCO + MuJoCo control
with integrated AI policy runner triggered by FSM IDs {500, 801}.

- Preserves original RPC features (zero torque, damp-hold, locked standing with 2s blend).
- Adds an AI locomotion loop (from policy_to_lowcmd_v4_patched.py) that starts
  when FSM is set to 500 or 801, and stops when FSM is changed to 0, 1 or 4.

Usage:
  python3 loco_rpc_server_bridge_v3_ai.py \
      --service unitree_loco_api \
      --domain 1 --iface lo \
      --policy_config /abs/path/to/g1_policy_only.yaml \
      --policy_rate 400

Notes:
- If --policy_config is not provided, AI start requests (FSM 500/801) will be rejected politely.
- The server uses one publisher loop (RecurrentThread) to send LowCmd. The AI loop
  computes and updates the command, which the publisher loop then sends (with CRC).
"""

import os, json, time, argparse, traceback, math, threading

# ---------- Third-party / ML ----------
import numpy as np
import torch
import yaml

# ---------- DDS core ----------
from unitree_sdk2py.core.channel import (
    ChannelSubscriber, ChannelPublisher, ChannelFactoryInitialize
)
from unitree_sdk2py.core.channel_name import GetServerChannelName, ChannelType
from unitree_sdk2py.utils.thread import RecurrentThread
from unitree_sdk2py.utils.crc import CRC

# ---------- RPC IDL (API) ----------
from unitree_sdk2py.idl.unitree_api.msg.dds_ import Request_         as Request
from unitree_sdk2py.idl.unitree_api.msg.dds_ import Response_        as Response
from unitree_sdk2py.idl.unitree_api.msg.dds_ import ResponseHeader_  as ResponseHeader
from unitree_sdk2py.idl.unitree_api.msg.dds_ import ResponseStatus_  as ResponseStatus
from unitree_sdk2py.idl.unitree_api.msg.dds_ import RequestIdentity_ as RequestIdentity

# ---------- Low-level state/cmd IDL (HG/G1) ----------
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_ as LowCmd      # IDL CLASS TYPE for topic
from unitree_sdk2py.idl.default            import unitree_hg_msg_dds__LowCmd_ as LowCmd_default  # FACTORY

# SportModeState for IMU terms (published by your bridge)
from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

# ---------- LOCO API IDs ----------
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

def smoothstep(a: float) -> float:
    """Cubic smoothstep in [0,1]."""
    a = 0.0 if a < 0.0 else 1.0 if a > 1.0 else a
    return a*a*(3.0 - 2.0*a)

# -------------------- Policy utils (from policy_to_lowcmd) --------------------
def get_gravity_orientation(quaternion: np.ndarray) -> np.ndarray:
    # Matches the working local runner
    qw, qx, qy, qz = quaternion
    g = np.zeros(3, dtype=np.float32)
    g[0] = 2 * (-qz * qx + qw * qy)
    g[1] = -2 * (qz * qy + qw * qx)
    g[2] = 1 - 2 * (qw * qw + qz * qz)
    return g

def load_policy(policy_path: str, device: torch.device):
    # Try TorchScript, then eager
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
        for k in ("policy", "model", "actor"):
            if k in obj and hasattr(obj[k], "eval"):
                obj[k].eval()
                return obj[k]
    raise RuntimeError("Unsupported policy format (neither TorchScript nor a nn.Module)")

# -------------------- PolicyRunner --------------------
class PolicyRunner:
    """
    Runs the AI locomotion loop (obs → policy → target_q → LowCmd) at a fixed inner rate.
    It never publishes to DDS directly; instead it updates the server's stream command.
    """
    def __init__(self, server, cfg_path: str, rate_hz: float):
        self.server = server
        self.cfg_path = cfg_path
        self.rate_hz = float(rate_hz)
        self.inner_dt = 1.0 / self.rate_hz

        # Load config
        with open(self.cfg_path, "r") as f:
            cfg = yaml.safe_load(f)

        self.policy_path        = cfg["policy_path"]
        self.kps                = np.array(cfg["kps"], dtype=np.float32)
        self.kds                = np.array(cfg["kds"], dtype=np.float32)
        self.q0                 = np.array(cfg["default_angles"], dtype=np.float32)
        self.ang_vel_scale      = float(cfg["ang_vel_scale"])
        self.dof_pos_scale      = float(cfg["dof_pos_scale"])
        self.dof_vel_scale      = float(cfg["dof_vel_scale"])
        self.action_scale       = float(cfg["action_scale"])
        self.cmd_scale          = np.array(cfg["cmd_scale"], dtype=np.float32)
        self.num_actions        = int(cfg["num_actions"])  # 12
        self.num_obs            = int(cfg["num_obs"])      # 47
        self.cmd_init           = np.array(cfg["cmd_init"], dtype=np.float32)
        self.control_decimation = int(cfg["control_decimation"])
        self.simulation_dt      = float(cfg["simulation_dt"])

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy = load_policy(self.policy_path, self.device)

        # IMU terms from SportModeState
        self._quat  = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self._omega = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self._imu_lock = threading.Lock()

        # Subscribe to SportModeState
        tried_topics = ["rt/sportmodestate", "sportmodestate", "lf/sportmodestate"]
        self.sub_sport = None
        for t in tried_topics:
            try:
                s = ChannelSubscriber(t, SportModeState_)
                s.Init(self._on_sportstate, 50)
                self.sub_sport = s
                break
            except Exception:
                continue
        if self.sub_sport is None:
            print("[WARN] PolicyRunner: Could not subscribe to SportModeState — IMU terms will be missing.")

        # Loop/thread
        self._thr = None
        self._stop = threading.Event()

        # State
        self.obs      = np.zeros(self.num_obs, dtype=np.float32)
        self.action   = np.zeros(self.num_actions, dtype=np.float32)
        self.target_q = self.q0.copy()
        self.cmd_vec  = self.cmd_init.astype(np.float32)
        self.ctr      = 0
        self.period   = 0.8  # seconds

    def _on_sportstate(self, msg: SportModeState_):
        imu = getattr(msg, "imu_state", None)
        if imu is not None:
            quat_arr = getattr(imu, "quaternion", None)
            gyro_arr = getattr(imu, "gyroscope", None)
            if quat_arr is not None and len(quat_arr) >= 4:
                quat = (float(quat_arr[0]), float(quat_arr[1]), float(quat_arr[2]), float(quat_arr[3]))
            else:
                quat = (1.0, 0.0, 0.0, 0.0)
            if gyro_arr is not None and len(gyro_arr) >= 3:
                omega = (float(gyro_arr[0]), float(gyro_arr[1]), float(gyro_arr[2]))
            else:
                omega = (0.0, 0.0, 0.0)
        else:
            # Legacy fallback
            iq = getattr(msg, "imu_quaternion", None)
            ig = getattr(msg, "imu_gyroscope", None)
            if iq is not None:
                quat = (float(getattr(iq, "w", 1.0)),
                        float(getattr(iq, "x", 0.0)),
                        float(getattr(iq, "y", 0.0)),
                        float(getattr(iq, "z", 0.0)))
            else:
                quat = (1.0, 0.0, 0.0, 0.0)
            if ig is not None:
                omega = (float(getattr(ig, "x", 0.0)),
                         float(getattr(ig, "y", 0.0)),
                         float(getattr(ig, "z", 0.0)))
            else:
                omega = (0.0, 0.0, 0.0)
        with self._imu_lock:
            self._quat[:]  = np.asarray(quat, dtype=np.float32)
            self._omega[:] = np.asarray(omega, dtype=np.float32)

    def start(self):
        if self._thr and self._thr.is_alive():
            return
        self._stop.clear()
        # Warm hold: PD to default pose for 0.7s (stabilize while DDS settles)
        warm = LowCmd_default()
        mtrs = warm.motor_cmd
        N = min(self.num_actions, len(mtrs))
        for i in range(N):
            m = mtrs[i]
            m.q  = float(self.q0[i])
            m.dq = 0.0
            m.kp = float(self.kps[i]) if np.ndim(self.kps) else float(self.kps)
            m.kd = float(self.kds[i]) if np.ndim(self.kds) else float(self.kds)
            m.tau = 0.0
        t_end = time.time() + 0.7
        while time.time() < t_end and not self._stop.is_set():
            self.server._set_stream_cmd(warm, cancel_damp=True, cancel_blend=True)
            time.sleep(0.01)

        # Loop thread
        self._thr = threading.Thread(target=self._run_loop, name="PolicyRunner", daemon=True)
        self._thr.start()
        print("[AI] PolicyRunner started.")

    def stop(self):
        self._stop.set()
        if self._thr:
            self._thr.join(timeout=1.0)
        self._thr = None
        print("[AI] PolicyRunner stopped.")

    def _run_loop(self):
        try:
            while not self._stop.is_set():
                loop_start = time.time()

                # Snapshot LowState from server
                low = self.server._last_lowstate
                q = dq = None
                if low is not None:
                    n = min(self.num_actions, len(low.motor_state))
                    q  = np.asarray([float(low.motor_state[i].q)  for i in range(n)], dtype=np.float32)
                    dq = np.asarray([float(low.motor_state[i].dq) for i in range(n)], dtype=np.float32)

                # IMU snapshot
                with self._imu_lock:
                    quat  = self._quat.copy()
                    omega = self._omega.copy()

                # Decide if we can run policy on this tick
                run_policy = False
                if q is not None and dq is not None and quat is not None and omega is not None:
                    if self.ctr % self.control_decimation == 0:
                        # Build obs
                        gravity = get_gravity_orientation(quat)
                        omega_s = omega * self.ang_vel_scale
                        qj      = (q  - self.q0) * self.dof_pos_scale
                        dqj     = (dq)          * self.dof_vel_scale

                        t = self.ctr * self.simulation_dt
                        phase = (t % self.period) / self.period
                        sinp, cosp = math.sin(2.0 * math.pi * phase), math.cos(2.0 * math.pi * phase)

                        self.obs[0:3] = omega_s
                        self.obs[3:6] = gravity
                        self.obs[6:9] = self.cmd_vec * self.cmd_scale
                        self.obs[9:9+self.num_actions] = qj
                        self.obs[9+self.num_actions:9+2*self.num_actions] = dqj
                        self.obs[9+2*self.num_actions:9+3*self.num_actions] = self.action
                        self.obs[9+3*self.num_actions:9+3*self.num_actions+2] = np.array([sinp, cosp], dtype=np.float32)

                        with torch.no_grad():
                            out = self.policy(torch.from_numpy(self.obs).to(self.device).unsqueeze(0))
                            if isinstance(out, (tuple, list)):
                                out = out[0]
                            self.action = out.detach().cpu().numpy().squeeze().astype(np.float32)

                        self.target_q = self.action * self.action_scale + self.q0
                        run_policy = True

                # Always publish PD command each inner tick (using server stream publisher)
                msg = LowCmd_default()
                motors = msg.motor_cmd
                N = min(self.num_actions, len(motors))
                if q is None or dq is None:
                    for i in range(N):
                        m = motors[i]
                        m.q  = float(self.q0[i])
                        m.dq = 0.0
                        m.kp = float(self.kps[i]) if np.ndim(self.kps) else float(self.kps)
                        m.kd = float(self.kds[i]) if np.ndim(self.kds) else float(self.kds)
                        m.tau = 0.0
                else:
                    for i in range(N):
                        m = motors[i]
                        m.q  = float(self.target_q[i])
                        m.dq = 0.0
                        m.kp = float(self.kps[i]) if np.ndim(self.kps) else float(self.kps)
                        m.kd = float(self.kds[i]) if np.ndim(self.kds) else float(self.kds)
                        m.tau = 0.0

                # Neutralize remaining actuators
                for i in range(N, len(motors)):
                    mi = motors[i]
                    mi.q = 0.0; mi.dq = 0.0; mi.kp = 0.0; mi.kd = 0.0; mi.tau = 0.0

                self.server._set_stream_cmd(msg, cancel_damp=True, cancel_blend=True)

                self.ctr += 1
                # Timing
                sleep_time = self.inner_dt - (time.time() - loop_start)
                if sleep_time > 0:
                    time.sleep(sleep_time)
        except Exception:
            print("[AI] PolicyRunner loop exception:")
            traceback.print_exc(limit=8)

# -------------------- Server --------------------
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

        # RX: lowstate (for capture-on-entry + policy)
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

        # AI policy runner (lazily constructed upon first start to avoid model load if unused)
        self._policy_runner = None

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
        print(f"  LOWCMD PUB: {TOPIC_LOWCMD}")
        if self.policy_cfg:
            print(f"  AI policy: {self.policy_cfg} @ {self.policy_rate} Hz")
        else:
            print(f"  AI policy: (disabled; provide --policy_config to enable)")
        print()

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
    def _ensure_policy_runner(self):
        if self._policy_runner is None:
            if not self.policy_cfg:
                raise RuntimeError("AI policy requested but --policy_config not provided.")
            self._policy_runner = PolicyRunner(self, self.policy_cfg, self.policy_rate)
        return self._policy_runner

    def _stop_policy_if_running(self):
        if self._policy_runner is not None:
            self._policy_runner.stop()

    def action_zero_torque(self):
        self._stop_policy_if_running()
        q = [0.0]*CONTROLLED_DOF
        cmd = _make_lowcmd(q, 0.0, 0.0, 0.0, mode_pr=0, mode_machine=0)
        self._set_stream_cmd(cmd, cancel_damp=True, cancel_blend=True)

    def action_damp_hold(self, kp=12.0, kd=6.0, warmup_s=0.3):
        self._stop_policy_if_running()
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
        self._stop_policy_if_running()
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
        """
        Start AI locomotion loop (policy runner). Called when FSM is 500 or 801.
        """
        pr = self._ensure_policy_runner()
        pr.start()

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
                    self.action_locked_standing(duration_s=2.0)
                    msg = "LockedStanding pose blending (2.0s)"
                elif fsm in (801, 500):
                    try:
                        self.action_running_mode()
                        msg = f"AI RunningMode started (fsm={fsm})"
                    except Exception as e:
                        code = 2
                        msg = f"AI start failed: {e}"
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

# -------------------- Response builder (kept identical to v2) --------------------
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

# -------------------- main --------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--service", default=os.getenv("LOCO_SERVICE_NAME", LOCO_SERVICE_NAME))
    ap.add_argument("--domain",  type=int, default=int(os.getenv("DOMAIN_ID", "1")))
    ap.add_argument("--iface",   default=os.getenv("INTERFACE", "lo"))
    ap.add_argument("--policy_config", default=os.getenv("POLICY_CONFIG", ""),
                    help="Path to YAML with policy + control params")
    ap.add_argument("--policy_rate", type=float, default=float(os.getenv("POLICY_RATE", "400")),
                    help="Inner AI PD publish rate (Hz)")
    args = ap.parse_args()

    policy_cfg = args.policy_config if args.policy_config else None

    _ = LocoRpcServerBridge(args.service, args.domain, args.iface,
                            policy_cfg=policy_cfg, policy_rate=args.policy_rate)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\\n[LOCO RPC] bye.")

if __name__ == "__main__":
    main()
