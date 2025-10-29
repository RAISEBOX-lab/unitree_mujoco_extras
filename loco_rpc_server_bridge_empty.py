#!/usr/bin/env python3
"""
loco_rpc_server_bridge.py — minimal RPC server for G1 LOCO

- Listens on rt/api/<service>/request
- Parses api_id + JSON parameter
- Builds a typed Response_ (ResponseHeader_ + RequestIdentity_ + ResponseStatus_(code))
- Publishes on rt/api/<service>/response

IMPORTANT: Your SDK’s ResponseStatus_ requires a positional 'code' only.
"""

import os, json, time, argparse, traceback

from unitree_sdk2py.core.channel import ChannelSubscriber, ChannelPublisher, ChannelFactoryInitialize
from unitree_sdk2py.core.channel_name import GetServerChannelName, ChannelType

# IDL: note identity uses RequestIdentity_ (there is no ResponseIdentity_ in your SDK)
from unitree_sdk2py.idl.unitree_api.msg.dds_ import Request_            as Request
from unitree_sdk2py.idl.unitree_api.msg.dds_ import Response_           as Response
from unitree_sdk2py.idl.unitree_api.msg.dds_ import ResponseHeader_     as ResponseHeader
from unitree_sdk2py.idl.unitree_api.msg.dds_ import ResponseStatus_     as ResponseStatus
from unitree_sdk2py.idl.unitree_api.msg.dds_ import RequestIdentity_    as RequestIdentity

from unitree_sdk2py.g1.loco.g1_loco_api import (
    LOCO_SERVICE_NAME,
    ROBOT_API_ID_LOCO_SET_FSM_ID,
    ROBOT_API_ID_LOCO_SET_BALANCE_MODE,
    ROBOT_API_ID_LOCO_SET_STAND_HEIGHT,
    ROBOT_API_ID_LOCO_SET_VELOCITY,
    ROBOT_API_ID_LOCO_SET_ARM_TASK,
)

def build_response(req: Request, code: int, text: str) -> Response:
    """
    Construct a Response_ strictly with positional args:
      ResponseStatus_(code)
      ResponseHeader_(identity, status)
      Response_(header, data, binary)

    If ResponseStatus_ has a 'message' field, we set it AFTER construction.
    """
    # ids
    try:
        rid   = int(req.header.identity.id)
        apiid = int(req.header.identity.api_id)
    except Exception:
        rid, apiid = -1, -1

    # identity
    try:
        ident = RequestIdentity(rid, apiid)  # positional ctor
    except Exception:
        ident = RequestIdentity()
        # fallback to attributes if needed
        try: ident.id = rid
        except Exception: pass
        try: ident.api_id = apiid
        except Exception: pass

    # status (positional ctor requires code)
    try:
        stat = ResponseStatus(int(code))
    except Exception:
        # if even that fails, last resort
        stat = ResponseStatus(int(code))

    # try to set message attribute if it exists in this SDK
    try:
        # Some SDKs include a message string; if absent, setattr will raise
        setattr(stat, "message", str(text))
    except Exception:
        pass  # okay, your SDK simply doesn't have it

    # header (positional ctor)
    try:
        hdr = ResponseHeader(ident, stat)
    except Exception:
        hdr = ResponseHeader()
        try: hdr.identity = ident
        except Exception: pass
        try: hdr.status = stat
        except Exception: pass

    # response (positional ctor: header, data(str), binary(bytes))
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

    # Pre-serialize to catch schema mismatches before publishing
    rsp.serialize()
    return rsp

class LocoRpcServerBridge:
    def __init__(self, service_name: str, domain: int, iface: str):
        self.service_name = service_name
        self.domain = domain
        self.iface = iface

        self.server_req_name = GetServerChannelName(self.service_name, ChannelType.RECV)
        self.server_rsp_name = GetServerChannelName(self.service_name, ChannelType.SEND)

        ChannelFactoryInitialize(self.domain, self.iface)

        self.sub_req = ChannelSubscriber(self.server_req_name, Request)
        self.pub_rsp = ChannelPublisher(self.server_rsp_name, Response)
        self.pub_rsp.Init()
        self.sub_req.Init(self._on_request, 64)

        print("[LOCO RPC] Server ready")
        print(f"  DOMAIN={self.domain} IFACE={self.iface}")
        print(f"  RECV: {self.server_req_name}")
        print(f"  SEND: {self.server_rsp_name}")
        print("")

    def _publish(self, rsp: Response):
        try:
            self.pub_rsp.Write(rsp, timeout=0.2)
        except Exception:
            print("  [ERR] publish failed (traceback):")
            traceback.print_exc(limit=6)

    def _on_request(self, req: Request):
        try:
            api_id = int(req.header.identity.api_id)
            try:
                param_raw = req.parameter or "{}"
            except Exception:
                param_raw = "{}"

            if isinstance(param_raw, str):
                try:
                    data = json.loads(param_raw)
                except Exception:
                    data = {}
            else:
                data = {}

            rid = int(getattr(getattr(req, "header", object()), "identity", object()).id)
            print(f"[REQ] id={rid} api_id={api_id} param={data}")

            code, msg = 0, "OK"

            if api_id == ROBOT_API_ID_LOCO_SET_FSM_ID:
                fsm = int(data.get("data", 0))
                print(f"  -> SetFsmId({fsm})")
                msg = f"FSM set to {fsm}"

            elif api_id == ROBOT_API_ID_LOCO_SET_BALANCE_MODE:
                mode = int(data.get("data", 0))
                print(f"  -> SetBalanceMode({mode})")
                msg = f"BalanceMode {mode}"

            elif api_id == ROBOT_API_ID_LOCO_SET_STAND_HEIGHT:
                h = float(data.get("data", 0.0))
                print(f"  -> SetStandHeight({h:.3f})")
                msg = f"StandHeight {h:.3f}"

            elif api_id == ROBOT_API_ID_LOCO_SET_VELOCITY:
                vel = data.get("velocity", [0.0, 0.0, 0.0])
                T   = float(data.get("duration", 1.0))
                vx = float(vel[0]) if len(vel) > 0 else 0.0
                vy = float(vel[1]) if len(vel) > 1 else 0.0
                wz = float(vel[2]) if len(vel) > 2 else 0.0
                print(f"  -> SetVelocity(vx={vx:.3f}, vy={vy:.3f}, w={wz:.3f}, T={T:.2f})")
                msg = f"Velocity {vx:.3f},{vy:.3f},{w:.3f} T={T:.2f}"

            elif api_id == ROBOT_API_ID_LOCO_SET_ARM_TASK:
                task = int(data.get("data", 0))
                print(f"  -> SetArmTask({task})")
                msg = f"ArmTask {task}"

            else:
                code = 2
                msg  = f"Unknown api_id {api_id}"
                print(f"  -> {msg}")

            # Build and pre-serialize the response
            try:
                rsp = build_response(req, code, msg)
                print(f"  [TX] Response(id={rid}, api_id={api_id}, code={code}, msg={msg})")
                self._publish(rsp)
            except Exception:
                print("  [CRITICAL] build/serialize response failed:")
                traceback.print_exc(limit=8)
                # As an ultimate fallback, send an empty-but-valid envelope with code only
                try:
                    rsp_fallback = build_response(req, code, "")
                    print("  [TX] Fallback Response (no message)")
                    self._publish(rsp_fallback)
                except Exception:
                    print("  [CRITICAL] fallback response also failed.")
                    traceback.print_exc(limit=8)

        except Exception:
            print("  [CRITICAL] handler exception:")
            traceback.print_exc(limit=8)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--service", default=os.getenv("LOCO_SERVICE_NAME", LOCO_SERVICE_NAME))
    ap.add_argument("--domain",  type=int, default=int(os.getenv("DOMAIN_ID", "1")))
    ap.add_argument("--iface",   default=os.getenv("INTERFACE", "lo"))
    args = ap.parse_args()

    srv = LocoRpcServerBridge(args.service, args.domain, args.iface)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[LOCO RPC] bye.")

if __name__ == "__main__":
    main()
