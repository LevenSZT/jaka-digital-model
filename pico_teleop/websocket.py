from __future__ import annotations

import base64
import hashlib
import json
import socket
import struct
from typing import Any, BinaryIO, Mapping, Optional


GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class WebSocketError(Exception):
    pass


def accept_key(client_key: str) -> str:
    digest = hashlib.sha1((client_key + GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def read_frame(rfile: BinaryIO) -> Optional[tuple[int, bytes]]:
    header = rfile.read(2)
    if not header:
        return None
    if len(header) != 2:
        raise WebSocketError("Incomplete WebSocket frame header")

    first, second = header
    opcode = first & 0x0F
    masked = bool(second & 0x80)
    length = second & 0x7F

    if length == 126:
        length_data = rfile.read(2)
        if len(length_data) != 2:
            raise WebSocketError("Incomplete extended frame length")
        length = struct.unpack("!H", length_data)[0]
    elif length == 127:
        length_data = rfile.read(8)
        if len(length_data) != 8:
            raise WebSocketError("Incomplete extended frame length")
        length = struct.unpack("!Q", length_data)[0]

    mask = b""
    if masked:
        mask = rfile.read(4)
        if len(mask) != 4:
            raise WebSocketError("Incomplete frame mask")

    payload = rfile.read(length)
    if len(payload) != length:
        raise WebSocketError("Incomplete frame payload")

    if masked:
        payload = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))

    return opcode, payload


def send_text(sock: socket.socket, data: str) -> None:
    payload = data.encode("utf-8")
    if len(payload) < 126:
        header = struct.pack("!BB", 0x81, len(payload))
    elif len(payload) < 65536:
        header = struct.pack("!BBH", 0x81, 126, len(payload))
    else:
        header = struct.pack("!BBQ", 0x81, 127, len(payload))
    sock.sendall(header + payload)


def send_json(sock: socket.socket, data: Mapping[str, Any]) -> None:
    send_text(sock, json.dumps(data, separators=(",", ":")))
