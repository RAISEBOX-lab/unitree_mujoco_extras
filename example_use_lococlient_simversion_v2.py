#!/usr/bin/env python3
import sys
import time
from dataclasses import dataclass
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

# NEW: import channel name helper + Response type
from unitree_sdk2py.core.channel_name import GetServerChannelName, ChannelType
from unitree_sdk2py.idl.unitree_api.msg.dds_ import Response_ as Response

@dataclass(frozen=True)
class TestOption:
    name: str
    id: int

# Available locomotion modes (ID mapping kept; name changed to RunningMode)
OPTION_LIST = [
    TestOption(name="ZeroTorque",      id=0),
    TestOption(name="Damp",            id=1),
    TestOption(name="LockedStanding",  id=2),
    TestOption(name="RunningMode",     id=3),
]

NAME2OPT = {opt.name.lower(): opt for opt in OPTION_LIST}
ID2OPT   = {opt.id: opt for opt in OPTION_LIST}

USAGE = """Usage:
  python3 example_use_lococlient_simversion.py [networkInterface] [domain_or_service] [service_name]

Examples:
  # Default DDS config (no arguments)
  python3 example_use_lococlient_simversion.py

  # Specify only network interface, keep default domain=1 and service="sport"
  python3 example_use_lococlient_simversion.py lo

  # Specify network interface and domain (e.g. domain=0)
  python3 example_use_lococlient_simversion.py lo 0

  # Old style: specify network interface and service (domain stays 1)
  python3 example_use_lococlient_simversion.py lo sport

  # Full: interface, domain, and service name
  python3 example_use_lococlient_simversion.py lo 0 sport

Inside the REPL:
  - Enter an ID (0/1/2/3) or a name (ZeroTorque, Damp, LockedStanding, RunningMode)
  - 'fsm <id>' : set an arbitrary FSM ID directly (e.g., 'fsm 801')
  - 'list'     : show available options
  - 'help'     : show this help
  - 'exit'/'quit'
"""

def print_options():
    print("\nAvailable options:")
    for opt in OPTION_LIST:
        print(f"  {opt.id}: {opt.name}")
    print()

def resolve_option(user_input: str):
    s = user_input.strip().lower()
    if s.isdigit():
        return ID2OPT.get(int(s))
    return NAME2OPT.get(s)

# --- NEW: background sniffer for LOCO responses ---
class ResponseSniffer:
    def __init__(self, service_name: str = "sport"):
        self.service_name = service_name
        self.sub = None

    def start(self):
        # Listen on server's SEND channel (responses)
        rsp_topic = GetServerChannelName(self.service_name, ChannelType.SEND)
        self.sub = ChannelSubscriber(rsp_topic, Response)
        self.sub.Init(self._cb, 64)
        print(f"[Sniffer] Subscribed to responses: {rsp_topic}")

    def _cb(self, rsp: Response):
        try:
            h = rsp.header
            rid = int(getattr(getattr(h, "identity", object()), "id", -1))
            api = int(getattr(getattr(h, "identity", object()), "api_id", -1))
            # ResponseStatus_ may or may not have 'message' in your SDK
            code = int(getattr(getattr(h, "status", object()), "code", -1))
            msg  = getattr(getattr(h, "status", object()), "message", "")
        except Exception:
            rid, api, code, msg = -1, -1, -1, ""

        data = ""
        try:
            data = str(getattr(rsp, "data", ""))[:200]
        except Exception:
            pass

        print(f"[Sniffer][RX] id={rid} api_id={api} code={code}"
              f"{' msg='+msg if msg else ''}"
              f"{' data='+data if data else ''}")

def main():
    # Defaults
    domain = 1
    service_name = "sport"

    if len(sys.argv) == 1:
        # No arguments: use default ChannelFactoryInitialize()
        print("[INFO] No network interface or domain provided.")
        print("[INFO] Calling ChannelFactoryInitialize() with default settings.")
        ChannelFactoryInitialize()
    else:
        net_if = sys.argv[1]  # e.g. 'lo', 'eth0'

        # Second argument (if present) can be either a domain (if numeric) or a service name
        if len(sys.argv) >= 3:
            arg2 = sys.argv[2]
            if arg2.isdigit():
                # Treat as domain
                domain = int(arg2)
                # Optional third arg becomes service name
                if len(sys.argv) >= 4:
                    service_name = sys.argv[3]
            else:
                # Keep default domain=1, treat arg2 as service name (old behavior)
                service_name = arg2

        # Example requested: `... example_use_lococlient_simversion.py lo 0`
        # -> net_if = "lo", domain = 0
        print(f"[INFO] Initializing DDS with domain={domain}, iface={net_if}")
        ChannelFactoryInitialize(domain, net_if)

    # Start response sniffer before issuing commands
    sniffer = ResponseSniffer(service_name)
    sniffer.start()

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

            if cmd.startswith("fsm "):
                parts = cmd.split()
                if len(parts) != 2:
                    print("Usage: fsm <integer_id>")
                    continue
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
                time.sleep(0.2)
                continue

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
                    code = client.SetFsmId(4)
                    print(f"   => SetFsmId(4) return code: {code}")
                elif opt.id == 3:
                    code = client.SetFsmId(801)
                    print(f"   => SetFsmId(801) return code: {code}")
                else:
                    print(f"Unknown ID {opt.id}. Nothing done.")
                    continue
            except Exception as e:
                print(f"Error while executing {opt.name}: {e}")

            time.sleep(0.2)  # small pause

    except KeyboardInterrupt:
        print("\nInterrupted. Exiting.")

if __name__ == "__main__":
    main()
