from __future__ import annotations

import json
import socket
import time
from dataclasses import dataclass
from typing import Optional, Tuple

from .schema import PicoPacket


@dataclass(frozen=True)
class ReceivedPacket:
    packet: PicoPacket
    remote: Tuple[str, int]
    received_at: float


class PicoUdpReceiver:
    """Receive Pico controller packets over UDP.

    Expected packet shape:
        {
          "timestamp": 123.456,
          "seq": 1,
          "left": {"valid": true, "position": [x,y,z], "rotation": [x,y,z,w]},
          "right": {"valid": true, "position": [x,y,z], "rotation": [x,y,z,w]}
        }
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 5005, timeout: float = 0.1):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.sock: Optional[socket.socket] = None
        self.latest: Optional[ReceivedPacket] = None

    def connect(self) -> None:
        if self.sock is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.settimeout(self.timeout)
        self.sock = sock

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
            self.sock = None

    def __enter__(self) -> "PicoUdpReceiver":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def recv_one(self) -> Optional[ReceivedPacket]:
        if self.sock is None:
            self.connect()
        assert self.sock is not None

        try:
            data, remote = self.sock.recvfrom(65535)
        except socket.timeout:
            return None

        decoded = json.loads(data.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("UDP packet must decode to a JSON object")

        received = ReceivedPacket(
            packet=PicoPacket.from_mapping(decoded),
            remote=remote,
            received_at=time.time(),
        )
        self.latest = received
        return received

    def drain_latest(self) -> Optional[ReceivedPacket]:
        """Read all currently queued packets and return the newest one."""
        newest = self.recv_one()
        if newest is None:
            return self.latest

        while True:
            item = self.recv_one()
            if item is None:
                return newest
            newest = item
