#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import socket
import ssl
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pico_teleop.websocket import send_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Drive the WebXR robot twin with a synthetic master-hand trajectory."
    )
    parser.add_argument("--host", default="127.0.0.1", help="WebXR server host or LAN IP.")
    parser.add_argument("--port", type=int, default=8443, help="WebXR server port.")
    parser.add_argument("--http", action="store_true", help="Use ws/http instead of wss/https.")
    parser.add_argument("--duration", type=float, default=24.0, help="Trajectory duration in seconds.")
    parser.add_argument("--rate", type=float, default=12.0, help="sim_control messages per second.")
    parser.add_argument(
        "--arms",
        default="left,right",
        help="Comma-separated arms to animate. Usually left,right.",
    )
    parser.add_argument(
        "--amplitude",
        type=float,
        default=0.055,
        help="Trajectory radius/amplitude in meters.",
    )
    parser.add_argument(
        "--freeze-rcm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Freeze runtime RCM points before playback.",
    )
    return parser


def fetch_sim_state(host: str, port: int, http: bool) -> dict:
    scheme = "http" if http else "https"
    url = f"{scheme}://{host}:{port}/sim_state"
    context = None if http else ssl._create_unverified_context()
    with urllib.request.urlopen(url, context=context, timeout=5.0) as response:
        return json.loads(response.read().decode("utf-8"))


def connect_websocket(host: str, port: int, http: bool) -> socket.socket:
    raw = socket.create_connection((host, port), timeout=5.0)
    sock = raw if http else ssl._create_unverified_context().wrap_socket(raw, server_hostname=host)
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    request = (
        "GET /ws HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        "Sec-WebSocket-Version: 13\r\n"
        "\r\n"
    )
    sock.sendall(request.encode("ascii"))
    response = b""
    while b"\r\n\r\n" not in response:
        chunk = sock.recv(4096)
        if not chunk:
            raise ConnectionError("WebSocket handshake closed by server")
        response += chunk
    if b" 101 " not in response.split(b"\r\n", 1)[0]:
        raise ConnectionError(response.decode("iso-8859-1", errors="replace"))
    sock.settimeout(None)
    return sock


def arm_tips(sim_state: dict, arms: list[str]) -> dict[str, list[float]]:
    by_name = {str(arm.get("name")): arm for arm in sim_state.get("arms", []) if isinstance(arm, dict)}
    missing = [arm for arm in arms if arm not in by_name or "tip" not in by_name[arm]]
    if missing:
        raise ValueError(f"Missing arm tip(s) in /sim_state: {', '.join(missing)}")
    return {arm: [float(v) for v in by_name[arm]["tip"]] for arm in arms}


def target_for(arm: str, origin: list[float], t: float, amplitude: float) -> list[float]:
    phase = 0.0 if arm == "left" else math.pi
    slow = 2.0 * math.pi * t
    fast = 4.0 * math.pi * t + phase
    side = -1.0 if arm == "left" else 1.0
    return [
        origin[0] + amplitude * 0.55 * math.sin(slow + phase),
        origin[1] + side * amplitude * 0.85 * math.sin(fast),
        origin[2] + amplitude * 0.45 * math.cos(slow),
    ]


def main() -> int:
    args = build_parser().parse_args()
    arms = [item.strip() for item in args.arms.split(",") if item.strip()]
    if not arms:
        print("No arms selected.", file=sys.stderr)
        return 2
    if args.duration <= 0 or args.rate <= 0:
        print("--duration and --rate must be positive.", file=sys.stderr)
        return 2

    sim_state = fetch_sim_state(args.host, args.port, args.http)
    origins = arm_tips(sim_state, arms)
    sock = connect_websocket(args.host, args.port, args.http)
    try:
        if args.freeze_rcm:
            send_json(
                sock,
                {
                    "type": "sim_set_rcm_from_current",
                    "timestamp": time.time(),
                    "broadcast_self": False,
                },
            )
            time.sleep(0.25)

        interval = 1.0 / args.rate
        start = time.monotonic()
        sent = 0
        while True:
            elapsed = time.monotonic() - start
            if elapsed > args.duration:
                break
            u = elapsed / args.duration
            for arm in arms:
                send_json(
                    sock,
                    {
                        "type": "sim_control",
                        "arm": arm,
                        "target_tip": target_for(arm, origins[arm], u, args.amplitude),
                        "timestamp": time.time(),
                        "broadcast_self": False,
                    },
                )
                sent += 1
            next_time = start + (math.floor(elapsed / interval) + 1) * interval
            time.sleep(max(0.0, next_time - time.monotonic()))
        print(f"sent={sent} arms={','.join(arms)} duration_s={args.duration:g}")
    finally:
        sock.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
