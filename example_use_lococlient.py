#!/usr/bin/env python3
import sys
import time
from dataclasses import dataclass
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

@dataclass(frozen=True)
class TestOption:
    name: str
    id: int

# Available locomotion modes (ID mapping kept; name changed to RunningMode)
OPTION_LIST = [
    TestOption(name="ZeroTorque",      id=0),  # Release all motors
    TestOption(name="Damp",            id=1),  # Apply damping
    TestOption(name="LockedStanding",  id=2),  # Lock in standing pose
    TestOption(name="RunningMode",     id=3),  # Enable running (was WalkingMode) -> SetFsmId(801)
]

NAME2OPT = {opt.name.lower(): opt for opt in OPTION_LIST}
ID2OPT   = {opt.id: opt for opt in OPTION_LIST}

USAGE = """Usage:
  python3 g1_lococlient.py <networkInterface>

Commands inside the REPL:
  - Enter an ID (0/1/2/3) or a name (ZeroTorque, Damp, LockedStanding, RunningMode)
  - 'fsm <id>' : set an arbitrary FSM ID directly (e.g., 'fsm 801')
  - 'list' : show available options
  - 'help' : show this help
  - 'exit' or 'quit' : leave the program
"""

def print_options():
    print("\nAvailable options:")
    for opt in OPTION_LIST:
        print(f"  {opt.id}: {opt.name}")
    print()

def resolve_option(user_input: str):
    """Return a TestOption or None from user input."""
    s = user_input.strip().lower()
    if s.isdigit():
        return ID2OPT.get(int(s))
    return NAME2OPT.get(s)

def main():
    if len(sys.argv) < 2:
        print(USAGE)
        sys.exit(1)

    net_if = sys.argv[1]  # e.g., 'enp2s0', 'eth0'
    ChannelFactoryInitialize(1, net_if)

    client = LocoClient()
    client.SetTimeout(10.0)
    client.Init()

    print("Connected. Type 'list' to see available options, or 'help' for help.")
    print_options()

    try:
        while True:
            try:
                user_input = input("Enter command ID/name or 'fsm <id>': ").strip()
            except EOFError:
                # e.g., Ctrl+D
                print("\nEOF received. Exiting.")
                break

            if not user_input:
                continue

            cmd = user_input.lower()
            if cmd in ("exit", "quit"):
                print("Exiting.")
                break
            if cmd in ("help", "?"):
                print(USAGE)
                continue
            if cmd == "list":
                print_options()
                continue

            # direct FSM setter: "fsm 801"
            if cmd.startswith("fsm "):
                parts = cmd.split()
                if len(parts) == 2:
                    try:
                        fsm_id = int(parts[1])
                    except ValueError:
                        print("Usage: fsm <integer_id>")
                        continue
                    print(f"-> SetFsmId({fsm_id}) ...")
                    try:
                        code = client.SetFsmId(fsm_id)
                        print(f"   => return code: {code}")
                    except Exception as e:
                        print(f"Error while setting FSM {fsm_id}: {e}")
                    time.sleep(0.5)
                    continue
                else:
                    print("Usage: fsm <integer_id>")
                    continue

            # Regular options
            opt = resolve_option(user_input)
            if not opt:
                print("Unrecognized option. Type 'list' to see valid choices, or use 'fsm <id>'.")
                continue

            print(f"-> Executing {opt.name} (id={opt.id}) ...")
            try:
                if opt.id == 0:
                    client.ZeroTorque()
                elif opt.id == 1:
                    client.Damp()
                elif opt.id == 2:
                    client.LockedStanding()
                elif opt.id == 3:
                    # Only here we call SetFsmId explicitly and PRINT the return code
                    code = client.SetFsmId(801)
                    print(f"   => SetFsmId(801) return code: {code}")
                else:
                    print(f"Unknown ID {opt.id}. Nothing done.")
                    continue
            except Exception as e:
                print(f"Error while executing {opt.name}: {e}")

            # Small pause to avoid hammering
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\nInterrupted. Exiting.")


if __name__ == "__main__":
    main()
