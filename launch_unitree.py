#!/usr/bin/env python3
"""
launch_unitree.py

Start three processes (each in its own working directory) and ensure clean shutdown
of all children when this script receives SIGINT/SIGTERM or when any child exits.

Usage:
    python3 launch_unitree.py
"""

import os
import signal
import subprocess
import time
from typing import List, Tuple

# Define the processes to run: (cwd, argv list, logfile name)
PROCS: List[Tuple[str, List[str], str]] = [
    ("~/unitree_mujoco/simulate_python",
     ["python3", "unitree_mujoco.py", "--scene", "scene_23dof.xml"],
     "unitree_mujoco.log"),
    ("~/unitree_mujoco_extras",
     ["python3", "odommodestate_bridge.py"],
     "odommodestate_bridge.log"),
    ("~/unitree_rl_gym",
     ["python3", "deploy/deploy_mujoco/policy_to_lowcmd_v10c_remote_trigger_dual_modes_with_rpc_arm_overlay.py",
      "--config", "deploy/deploy_mujoco/configs/g1_policy_only.yaml",
      "--iface", "lo", "--domain", "1", "--rate", "400",
      "--service", "sport", "--also_service", "unitree_loco_api"],
     "policy_to_lowcmd.log"),
]


def expand(path: str) -> str:
    return os.path.expanduser(path)


def start_processes():
    procs = []
    for cwd, argv, logname in PROCS:
        cwd_exp = expand(cwd)
        os.makedirs(cwd_exp, exist_ok=True)  # harmless if exists
        logpath = os.path.join(cwd_exp, logname)
        # Open logfile in append mode (so you keep previous logs)
        logf = open(logpath, "ab", buffering=0)  # unbuffered binary
        # Start each process in its own process group so we can kill the whole group later
        p = subprocess.Popen(
            argv,
            cwd=cwd_exp,
            stdout=logf,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,  # POSIX: start new session/process group
        )
        print(f"Started PID {p.pid} -> {' '.join(argv)} (cwd: {cwd_exp})  log: {logpath}")
        procs.append((p, logf, argv, cwd_exp))
    return procs


def terminate_processes(procs, grace=3.0):
    print("Terminating children...")
    for p, _, argv, _ in procs:
        try:
            pgid = os.getpgid(p.pid)
            print(f" -> sending SIGTERM to process group {pgid} (pid {p.pid})")
            os.killpg(pgid, signal.SIGTERM)
        except Exception as e:
            print(f"   could not send SIGTERM to pid {p.pid}: {e}")

    # wait up to grace seconds for them to exit
    deadline = time.time() + grace
    while time.time() < deadline:
        if all((p.poll() is not None) for p, _, _, _ in procs):
            break
        time.sleep(0.1)

    # force-kill remaining
    for p, _, argv, _ in procs:
        if p.poll() is None:
            try:
                pgid = os.getpgid(p.pid)
                print(f" -> sending SIGKILL to process group {pgid} (pid {p.pid})")
                os.killpg(pgid, signal.SIGKILL)
            except Exception as e:
                print(f"   could not send SIGKILL to pid {p.pid}: {e}")

    # close log files
    for _, logf, argv, _ in procs:
        try:
            logf.close()
        except Exception:
            pass
    print("All children terminated.")


def main():
    procs = start_processes()
    exiting = False

    def _on_signal(signum, frame):
        nonlocal exiting
        if exiting:
            return
        print(f"\nLauncher received signal {signum}, shutting down...")
        exiting = True
        terminate_processes(procs)

    # catch SIGINT and SIGTERM
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        # monitor loop: if any child exits, terminate the rest and exit with its code
        while True:
            for p, _, argv, cwd in procs:
                ret = p.poll()
                if ret is not None:
                    print(f"Process PID {p.pid} ({' '.join(argv)}) exited with code {ret}.")
                    # terminate others
                    terminate_processes(procs)
                    # exit with the same code (or 0 if normal)
                    raise SystemExit(ret if ret is not None else 0)
            time.sleep(0.2)
    except SystemExit as e:
        code = int(e.code) if isinstance(e.code, (int, str)) else 0
        print(f"Launcher exiting with code {code}.")
        raise SystemExit(code)
    except Exception as e:
        print(f"Launcher encountered exception: {e}")
        terminate_processes(procs)
        raise


if __name__ == "__main__":
    main()
