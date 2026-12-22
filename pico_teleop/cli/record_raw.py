from __future__ import annotations

import argparse
import json
import sys

from pico_teleop.receiver import PicoUdpReceiver


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Record raw Pico UDP packets as JSONL.")
    parser.add_argument("--host", default="0.0.0.0", help="Local bind address.")
    parser.add_argument("--port", type=int, default=5005, help="Local UDP port.")
    parser.add_argument("--timeout", type=float, default=0.1, help="Socket timeout in seconds.")
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    count = 0

    with PicoUdpReceiver(host=args.host, port=args.port, timeout=args.timeout) as receiver:
        print(f"Recording Pico UDP packets on {args.host}:{args.port} -> {args.output}", file=sys.stderr)
        with open(args.output, "a", encoding="utf-8") as f:
            try:
                while True:
                    received = receiver.recv_one()
                    if received is None:
                        continue
                    row = {
                        "received_at": received.received_at,
                        "remote": {"host": received.remote[0], "port": received.remote[1]},
                        "packet": received.packet.raw,
                    }
                    f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    f.flush()
                    count += 1
                    if count % 100 == 0:
                        print(f"recorded={count}", file=sys.stderr)
            except KeyboardInterrupt:
                print(f"\nStopped. recorded={count}", file=sys.stderr)
                return 0


if __name__ == "__main__":
    raise SystemExit(main())
