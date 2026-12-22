from __future__ import annotations

import argparse
import sys
import time

from pico_teleop.connection import HeadsetConnection
from pico_teleop.receiver import PicoUdpReceiver


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Monitor effective Pico headset connection over UDP.")
    parser.add_argument("--host", default="0.0.0.0", help="Local bind address.")
    parser.add_argument("--port", type=int, default=5005, help="Local UDP port.")
    parser.add_argument("--timeout", type=float, default=0.1, help="Socket timeout in seconds.")
    parser.add_argument("--stale-after", type=float, default=1.0, help="Seconds without packets before disconnected.")
    parser.add_argument("--print-rate", type=float, default=2.0, help="Status print rate in Hz.")
    parser.add_argument("--allow-peer-switch", action="store_true", help="Do not lock to the first sender address.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    connection = HeadsetConnection(
        stale_after_s=args.stale_after,
        lock_first_peer=not args.allow_peer_switch,
    )
    min_interval = 1.0 / args.print_rate if args.print_rate > 0 else 0.0
    last_print = 0.0

    with PicoUdpReceiver(host=args.host, port=args.port, timeout=args.timeout) as receiver:
        print(f"Waiting for Pico headset on UDP {args.host}:{args.port}", file=sys.stderr)
        try:
            while True:
                received = receiver.recv_one()
                if received is not None:
                    connection.update(received)

                now = time.time()
                if now - last_print < min_interval:
                    continue
                last_print = now
                snapshot = connection.snapshot(now)
                remote = "none" if snapshot.remote is None else f"{snapshot.remote[0]}:{snapshot.remote[1]}"
                age = "none" if snapshot.age_s is None else f"{snapshot.age_s:.3f}s"
                print(
                    "connected={connected} device_id={device_id} remote={remote} "
                    "last_type={last_type} last_seq={last_seq} packets={packets} "
                    "pose_packets={pose_packets} dropped_seq={dropped_seq} "
                    "pose_hz={pose_hz:.2f} age={age}".format(
                        connected=snapshot.connected,
                        device_id=snapshot.device_id or "unknown",
                        remote=remote,
                        last_type=snapshot.last_packet_type or "none",
                        last_seq=snapshot.last_seq if snapshot.last_seq is not None else "none",
                        packets=snapshot.packets,
                        pose_packets=snapshot.pose_packets,
                        dropped_seq=snapshot.dropped_seq,
                        pose_hz=snapshot.frequency_hz,
                        age=age,
                    )
                )
        except KeyboardInterrupt:
            print("\nStopped.", file=sys.stderr)
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
