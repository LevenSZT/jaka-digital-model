from __future__ import annotations

import argparse
import sys
import time

from pico_teleop.formatting import format_packet
from pico_teleop.receiver import PicoUdpReceiver


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Print Pico controller pose packets from UDP.")
    parser.add_argument("--host", default="0.0.0.0", help="Local bind address.")
    parser.add_argument("--port", type=int, default=5005, help="Local UDP port.")
    parser.add_argument("--timeout", type=float, default=0.1, help="Socket timeout in seconds.")
    parser.add_argument("--rate", type=float, default=10.0, help="Maximum print rate in Hz.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    min_interval = 1.0 / args.rate if args.rate > 0 else 0.0
    last_print = 0.0
    with PicoUdpReceiver(host=args.host, port=args.port, timeout=args.timeout) as receiver:
        print(f"Listening for Pico UDP packets on {args.host}:{args.port}", file=sys.stderr)
        try:
            while True:
                received = receiver.recv_one()
                now = time.time()
                if received is None:
                    continue
                if now - last_print < min_interval:
                    continue
                last_print = now
                print(format_packet(received.packet))
                print(f"remote={received.remote[0]}:{received.remote[1]} received_at={received.received_at:.6f}")
                print("-" * 100)
        except KeyboardInterrupt:
            print("\nStopped.", file=sys.stderr)
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
