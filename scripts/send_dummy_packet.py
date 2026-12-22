#!/usr/bin/env python3
import argparse
import json
import math
import socket
import time


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Send dummy Pico-like UDP packets for receiver testing.")
    parser.add_argument("--host", default="127.0.0.1", help="Receiver host.")
    parser.add_argument("--port", type=int, default=5005, help="Receiver UDP port.")
    parser.add_argument("--rate", type=float, default=30.0, help="Send rate in Hz.")
    parser.add_argument("--count", type=int, default=300, help="Number of packets to send. Use 0 forever.")
    return parser


def make_packet(seq: int) -> dict:
    t = time.time()
    phase = seq * 0.03
    return {
        "type": "pose",
        "device_id": "dummy-pico",
        "timestamp": t,
        "seq": seq,
        "left": {
            "valid": True,
            "position": [0.2 * math.sin(phase), 1.1, 0.3 * math.cos(phase)],
            "rotation": [0.0, 0.0, math.sin(phase * 0.5), math.cos(phase * 0.5)],
            "trigger": 0.0,
            "grip": 1.0 if seq % 120 > 30 else 0.0,
            "primary_button": seq % 90 < 10,
            "secondary_button": False,
            "joystick": [math.sin(phase), math.cos(phase)],
        },
        "right": {
            "valid": True,
            "position": [0.25 * math.cos(phase), 1.0, 0.2 * math.sin(phase)],
            "rotation": [0.0, math.sin(phase * 0.5), 0.0, math.cos(phase * 0.5)],
            "trigger": min(1.0, (seq % 60) / 60.0),
            "grip": 0.0,
            "primary_button": False,
            "secondary_button": seq % 100 < 10,
            "joystick": [0.0, 0.0],
        },
    }


def main() -> int:
    args = build_parser().parse_args()
    interval = 1.0 / args.rate if args.rate > 0 else 0.0
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    seq = 0
    while args.count == 0 or seq < args.count:
        payload = json.dumps(make_packet(seq), separators=(",", ":")).encode("utf-8")
        sock.sendto(payload, (args.host, args.port))
        seq += 1
        if interval > 0:
            time.sleep(interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
