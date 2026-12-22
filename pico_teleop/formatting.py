from __future__ import annotations

from typing import Optional

from .schema import ControllerPose, PicoPacket


def format_controller(name: str, pose: Optional[ControllerPose]) -> str:
    if pose is None:
        return f"{name}: missing"

    px, py, pz = pose.position
    qx, qy, qz, qw = pose.rotation_xyzw
    sx, sy = pose.joystick
    return (
        f"{name}: valid={pose.valid} "
        f"pos=({px:+.4f}, {py:+.4f}, {pz:+.4f}) "
        f"quat_xyzw=({qx:+.4f}, {qy:+.4f}, {qz:+.4f}, {qw:+.4f}) "
        f"trigger={pose.trigger:.3f} grip={pose.grip:.3f} "
        f"primary={int(pose.primary_button)} secondary={int(pose.secondary_button)} "
        f"menu={int(pose.menu_button)} stick=({sx:+.3f}, {sy:+.3f})"
    )


def format_packet(packet: PicoPacket) -> str:
    timestamp = "none" if packet.timestamp is None else f"{packet.timestamp:.6f}"
    seq = "none" if packet.seq is None else str(packet.seq)
    return "\n".join(
        [
            f"seq={seq} timestamp={timestamp}",
            format_controller("left ", packet.left),
            format_controller("right", packet.right),
        ]
    )
