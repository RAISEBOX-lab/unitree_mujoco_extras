#!/usr/bin/env python3
"""
launch_unitree_v3.py

Start three processes (each in its own working directory) and ensure clean shutdown
of all children when this script receives SIGINT/SIGTERM or when any child exits.

Usage:
    python3 launch_unitree_v3.py
"""

import os
import signal
import subprocess
import time
from typing import List, Tuple

# ----------------------------------------------------------------------
# Robust base directory detection:
# We try known candidates and pick the first one that actually contains
# the 'unitree_mujoco' folder.
#   - /home/simulations
#   - /home/user
#   - parent of this script (for safety)
# ----------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_OF_SCRIPT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

CANDIDATES = [
    "/home/simulations",
    "/home/user",
    PARENT_OF_SCRIPT,
]

BASE_DIR = None
for base in CANDIDATES:
    if os.path.isdir(os.path.join(base, "unitree_mujoco")):
        BASE_DIR = base
        break

if BASE_DIR is None:
    raise RuntimeError(
        f"Could not find a valid base directory. "
        f"Tried: {', '.join(CANDIDATES)}. "
        f"Expected to find 'unitree_mujoco' under one of them."
    )

print(f"[launch_unitree_v3] Base directory detected: {BASE_DIR}")

# Absolute paths to scripts/configs
MUJOCO_CWD = os.path.join(BASE_DIR, "unitree_mujoco", "simulate_python")
MUJOCO_SCRIPT = os.path.join(MUJOCO_CWD, "unitree_mujoco.py")

EXTRAS_CWD = os.path.join(BASE_DIR, "unitree_mujoco_extras")
EXTRAS_SCRIPT = os.path.join(EXTRAS_CWD, "odommodestate_bridge.py")

GYM_CWD = os.path.join(BASE_DIR, "unitree_rl_gym")
POLICY_SCRIPT = os.path.join(
    GYM_CWD,
    "deploy",
    "deploy_mujoco",
    "policy_to_lowcmd_v11b_remote_trigger_dual_modes_with_rpc_arm_overlay.py",
)
POLICY_CONFIG = os.path.join(
    GYM_CWD,
    "deploy",
    "deploy_mujoco",
    "configs",
    "g1_policy_only.yaml",
)

# Python executable (use g1 venv)
PYTHON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "g1", "bin", "python3")
if not os.path.isfile(PYTHON):
    PYTHON = "/home/raisebox/Projects/unitree-g1-gangnam-style/g1/bin/python3"

# Define the processes to run: (cwd, argv list, logfile name)
PROCS: List[Tuple[str, List[str], str]] = [
    (
        MUJOCO_CWD,
        [PYTHON, MUJOCO_SCRIPT, "--scene", "scene_23dof.xml"],
        "unitree_mujoco.log",
    ),
    (
        EXTRAS_CWD,
        [PYTHON, EXTRAS_SCRIPT],
        "odommodestate_bridge.log",
    ),
    (
        GYM_CWD,
        [
            PYTHON,
            POLICY_SCRIPT,
            "--config",
            POLICY_CONFIG,
            "--iface",
            "lo",
            "--domain",
            "1",
            "--rate",
            "400",
            "--service",
            "sport",
            "--also_service",
            "unitree_loco_api",
        ],
        "policy_to_lowcmd.log",
    ),
]


def start_processes():
    procs = []
    for cwd, argv, logname in PROCS:
        cwd_abs = os.path.abspath(cwd)
        os.makedirs(cwd_abs, exist_ok=True)  # harmless if exists
        logpath = os.path.join(cwd_abs, logname)
        # Open logfile in append mode (so you keep previous logs)
        logf = open(logpath, "ab", buffering=0)  # unbuffered binary
        print(
            f"[launch_unitree_v3] Starting -> {' '.join(argv)} "
            f"(cwd: {cwd_abs})  log: {logpath}"
        )
        # Start each process in its own process group so we can kill the whole group later
        p = subprocess.Popen(
            argv,
            cwd=cwd_abs,
            stdout=logf,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,  # POSIX: start new session/process group
        )
        print(
            f"[launch_unitree_v3] Started PID {p.pid} -> {' '.join(argv)} "
            f"(cwd: {cwd_abs})"
        )
        procs.append((p, logf, argv, cwd_abs, logpath))
    return procs


def terminate_processes(procs, grace=3.0):
    print("[launch_unitree_v3] Terminating children...")
    for p, _, argv, _, _ in procs:
        try:
            pgid = os.getpgid(p.pid)
            print(f" -> sending SIGTERM to process group {pgid} (pid {p.pid})")
            os.killpg(pgid, signal.SIGTERM)
        except Exception as e:
            print(f"   could not send SIGTERM to pid {p.pid}: {e}")

    # wait up to grace seconds for them to exit
    deadline = time.time() + grace
    while time.time() < deadline:
        if all((p.poll() is not None) for p, _, _, _, _ in procs):
            break
        time.sleep(0.1)

    # force-kill remaining
    for p, _, argv, _, _ in procs:
        if p.poll() is None:
            try:
                pgid = os.getpgid(p.pid)
                print(f" -> sending SIGKILL to process group {pgid} (pid {p.pid})")
                os.killpg(pgid, signal.SIGKILL)
            except Exception as e:
                print(f"   could not send SIGKILL to pid {p.pid}: {e}")

    # close log files
    for _, logf, argv, _, _ in procs:
        try:
            logf.close()
        except Exception:
            pass
    print("[launch_unitree_v3] All children terminated.")


def main():
    procs = start_processes()
    exiting = False

    def _on_signal(signum, frame):
        nonlocal exiting
        if exiting:
            return
        print(f"\n[launch_unitree_v3] Launcher received signal {signum}, shutting down...")
        exiting = True
        terminate_processes(procs)

    # catch SIGINT and SIGTERM
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        # monitor loop: if any child exits, terminate the rest and exit with its code
        while True:
            for p, _, argv, cwd, logpath in procs:
                ret = p.poll()
                if ret is not None:
                    print(
                        f"[launch_unitree_v3] Process PID {p.pid} "
                        f"({' '.join(argv)}) exited with code {ret}."
                    )
                    print(f"[launch_unitree_v3] See log: {logpath}")
                    # terminate others
                    terminate_processes(procs)
                    # exit with the same code (or 0 if normal)
                    raise SystemExit(ret if ret is not None else 0)
            time.sleep(0.2)
    except SystemExit as e:
        code = int(e.code) if isinstance(e.code, (int, str)) else 0
        print(f"[launch_unitree_v3] Launcher exiting with code {code}.")
        raise SystemExit(code)
    except Exception as e:
        print(f"[launch_unitree_v3] Launcher encountered exception: {e}")
        terminate_processes(procs)
        raise


if __name__ == "__main__":
    main()

