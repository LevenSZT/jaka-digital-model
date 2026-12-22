from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Tuple

from .receiver import ReceivedPacket


@dataclass(frozen=True)
class ConnectionSnapshot:
    connected: bool
    device_id: Optional[str]
    remote: Optional[Tuple[str, int]]
    last_packet_type: Optional[str]
    last_seq: Optional[int]
    packets: int
    dropped_seq: int
    pose_packets: int
    frequency_hz: float
    age_s: Optional[float]


class HeadsetConnection:
    """Track whether a real Pico-side sender is connected and healthy."""

    def __init__(self, stale_after_s: float = 1.0, lock_first_peer: bool = True):
        self.stale_after_s = stale_after_s
        self.lock_first_peer = lock_first_peer
        self.device_id: Optional[str] = None
        self.remote: Optional[Tuple[str, int]] = None
        self.last_packet_type: Optional[str] = None
        self.last_seq: Optional[int] = None
        self.last_received_at: Optional[float] = None
        self.first_pose_at: Optional[float] = None
        self.last_pose_at: Optional[float] = None
        self.packets = 0
        self.pose_packets = 0
        self.dropped_seq = 0

    def update(self, received: ReceivedPacket) -> bool:
        packet = received.packet

        if self.lock_first_peer and self.remote is not None and received.remote != self.remote:
            return False

        if self.device_id is not None and packet.device_id is not None and packet.device_id != self.device_id:
            return False

        if self.remote is None:
            self.remote = received.remote
        if self.device_id is None and packet.device_id is not None:
            self.device_id = packet.device_id

        self.packets += 1
        self.last_packet_type = packet.packet_type
        self.last_received_at = received.received_at

        if packet.seq is not None:
            if self.last_seq is not None and packet.seq > self.last_seq + 1:
                self.dropped_seq += packet.seq - self.last_seq - 1
            self.last_seq = packet.seq

        if packet.packet_type == "pose" or packet.left is not None or packet.right is not None:
            self.pose_packets += 1
            if self.first_pose_at is None:
                self.first_pose_at = received.received_at
            self.last_pose_at = received.received_at

        return True

    def snapshot(self, now: Optional[float] = None) -> ConnectionSnapshot:
        now = time.time() if now is None else now
        age_s = None if self.last_received_at is None else now - self.last_received_at
        connected = age_s is not None and age_s <= self.stale_after_s

        duration = 0.0
        if self.first_pose_at is not None and self.last_pose_at is not None:
            duration = max(0.0, self.last_pose_at - self.first_pose_at)
        frequency_hz = self.pose_packets / duration if duration > 0 else 0.0

        return ConnectionSnapshot(
            connected=connected,
            device_id=self.device_id,
            remote=self.remote,
            last_packet_type=self.last_packet_type,
            last_seq=self.last_seq,
            packets=self.packets,
            dropped_seq=self.dropped_seq,
            pose_packets=self.pose_packets,
            frequency_hz=frequency_hz,
            age_s=age_s,
        )
