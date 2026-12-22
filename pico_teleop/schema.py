from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence, Tuple


Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]


def _float_tuple(values: Any, length: int, field: str) -> Tuple[float, ...]:
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f"{field} must be a sequence of length {length}")
    if len(values) != length:
        raise ValueError(f"{field} must have length {length}, got {len(values)}")
    return tuple(float(v) for v in values)


def _get_first(data: Mapping[str, Any], names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        if name in data:
            return data[name]
    return default


@dataclass(frozen=True)
class ControllerPose:
    valid: bool
    position: Vec3
    rotation_xyzw: Quat
    trigger: float = 0.0
    grip: float = 0.0
    primary_button: bool = False
    secondary_button: bool = False
    menu_button: bool = False
    joystick: Tuple[float, float] = (0.0, 0.0)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ControllerPose":
        position = _float_tuple(
            _get_first(data, ("position", "pos", "p"), (0.0, 0.0, 0.0)),
            3,
            "position",
        )
        rotation = _float_tuple(
            _get_first(data, ("rotation", "quaternion", "quat", "q"), (0.0, 0.0, 0.0, 1.0)),
            4,
            "rotation",
        )
        joystick = _float_tuple(
            _get_first(data, ("joystick", "thumbstick", "stick"), (0.0, 0.0)),
            2,
            "joystick",
        )

        explicit_valid = _get_first(data, ("valid", "is_valid", "tracked"), None)
        valid = bool(explicit_valid) if explicit_valid is not None else True

        return cls(
            valid=valid,
            position=position,  # type: ignore[arg-type]
            rotation_xyzw=rotation,  # type: ignore[arg-type]
            trigger=float(_get_first(data, ("trigger", "trigger_value"), 0.0)),
            grip=float(_get_first(data, ("grip", "grip_value"), 0.0)),
            primary_button=bool(_get_first(data, ("primary_button", "primary", "a", "x"), False)),
            secondary_button=bool(_get_first(data, ("secondary_button", "secondary", "b", "y"), False)),
            menu_button=bool(_get_first(data, ("menu_button", "menu"), False)),
            joystick=joystick,  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class PicoPacket:
    packet_type: str
    device_id: Optional[str]
    timestamp: Optional[float]
    seq: Optional[int]
    left: Optional[ControllerPose]
    right: Optional[ControllerPose]
    raw: Mapping[str, Any]

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "PicoPacket":
        left_data = data.get("left")
        right_data = data.get("right")

        left = ControllerPose.from_mapping(left_data) if isinstance(left_data, Mapping) else None
        right = ControllerPose.from_mapping(right_data) if isinstance(right_data, Mapping) else None

        timestamp = _get_first(data, ("timestamp", "time", "t"), None)
        seq = _get_first(data, ("seq", "sequence", "frame"), None)
        packet_type = str(_get_first(data, ("type", "packet_type", "kind"), "pose"))
        device_id = _get_first(data, ("device_id", "device", "headset_id", "source"), None)

        return cls(
            packet_type=packet_type,
            device_id=str(device_id) if device_id is not None else None,
            timestamp=float(timestamp) if timestamp is not None else None,
            seq=int(seq) if seq is not None else None,
            left=left,
            right=right,
            raw=data,
        )
