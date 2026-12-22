from __future__ import annotations

import argparse
import copy
import numpy as np
import json
import mimetypes
import socket
import ssl
import sys
import threading
import time
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Mapping, Optional

from .connection import HeadsetConnection
from .formatting import format_packet
from .receiver import ReceivedPacket
from .schema import PicoPacket
from .sim.config import load_sim_config, load_yaml
from .sim.ik import solve_position_ik
from .sim.joint_state import load_joint_state_by_arm
from .sim.official_urdf_ik import solve_official_position_ik, OfficialIKResult, validate_control_step
from .sim.official_urdf_state import arm_urdf_path, build_official_urdf_state, official_tool_geometry
from .sim.state import build_sim_state
from .sim.urdf_model import parse_urdf
from .sim.solid_tools import binary_stl, tool_parts
from .websocket import WebSocketError, accept_key, read_frame, send_json


ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = ROOT / "webxr"
JAKA_DESCRIPTION_ROOT = ROOT / "external" / "jaka_ros2_zu3" / "src" / "jaka_description"


class WebXRState:
    def __init__(
        self,
        stale_after_s: float = 1.0,
        sim_config: str | None = None,
        joint_state: str | None = None,
        rcm_config: str | None = None,
    ):
        self.connection = HeadsetConnection(stale_after_s=stale_after_s)
        self.latest: Optional[ReceivedPacket] = None
        self.sim_config = sim_config
        self.joint_state = joint_state
        self.rcm_config = rcm_config
        self.rcm_config_data = load_yaml(rcm_config) if rcm_config else {}
        self.sim_config_data = load_sim_config(sim_config) if sim_config else None
        self.use_official_urdf = bool(
            self.sim_config_data and self.sim_config_data.get("official_assets", {}).get("urdf")
        )
        self.official_models = self._load_official_models()
        self.solid_tool_assets = {}
        for arm_name, arm in (self.sim_config_data or {}).get("arms", {}).items():
            if arm.get("solid_tool") and arm.get("enabled", True):
                for part in tool_parts(arm["solid_tool"])[0]:
                    url = f"/assets/solid_tools/{arm_name}/{part['name']}.stl"
                    self.solid_tool_assets[url] = binary_stl(part["triangles"])
        self.runtime_rcm_by_arm: dict[str, list[float]] = {}
        self.wrist_reference = {}
        self.wrist_arm_reference = {}
        self.wrist_tip_reference = {}
        self.control_times = {}
        self.q_by_arm = (
            load_joint_state_by_arm(joint_state, self.sim_config_data)
            if joint_state and self.sim_config_data
            else {}
        )
        if self.sim_config_data:
            for arm_name, arm_cfg in self.sim_config_data.get("arms", {}).items():
                if arm_cfg.get("enabled", True) and arm_name not in self.q_by_arm:
                    self.q_by_arm[arm_name] = [float(item) for item in arm_cfg["home_q"]]
        self.lock = threading.Lock()
        self.client_lock = threading.Lock()
        self.ws_clients: set[socket.socket] = set()

    def register_client(self, client: socket.socket) -> None:
        with self.client_lock:
            self.ws_clients.add(client)

    def unregister_client(self, client: socket.socket) -> None:
        with self.client_lock:
            self.ws_clients.discard(client)

    def broadcast_json(self, data: Mapping[str, object], exclude: socket.socket | None = None) -> None:
        with self.client_lock:
            clients = [client for client in self.ws_clients if client is not exclude]

        dead_clients: list[socket.socket] = []
        for client in clients:
            try:
                send_json(client, data)
            except OSError:
                dead_clients.append(client)

        if dead_clients:
            with self.client_lock:
                for client in dead_clients:
                    self.ws_clients.discard(client)

    def update_packet(self, packet: PicoPacket, remote_host: str, remote_port: int) -> None:
        received = ReceivedPacket(packet=packet, remote=(remote_host, remote_port), received_at=time.time())
        with self.lock:
            accepted = self.connection.update(received)
            if accepted:
                self.latest = received

    def status(self) -> dict:
        with self.lock:
            snapshot = self.connection.snapshot()
            return {
                "connected": snapshot.connected,
                "device_id": snapshot.device_id,
                "remote": None if snapshot.remote is None else f"{snapshot.remote[0]}:{snapshot.remote[1]}",
                "last_packet_type": snapshot.last_packet_type,
                "last_seq": snapshot.last_seq,
                "packets": snapshot.packets,
                "pose_packets": snapshot.pose_packets,
                "dropped_seq": snapshot.dropped_seq,
                "pose_hz": round(snapshot.frequency_hz, 2),
                "age_s": None if snapshot.age_s is None else round(snapshot.age_s, 3),
            }

    def sim_state(self) -> dict:
        if not self.sim_config:
            return {"type": "sim_state", "arms": [], "frame": None, "abdomen": None}
        if self.use_official_urdf and self.sim_config_data and self.official_models:
            return build_official_urdf_state(
                self.sim_config,
                self.joint_state,
                self.q_by_arm,
                config_override=self.sim_config_data,
                model_override=self.official_models,
                rcm_override=self.runtime_rcm_by_arm,
            )
        return build_sim_state(self.sim_config, self.joint_state, self.q_by_arm, rcm_override=self.runtime_rcm_by_arm)

    def begin_control(self, arm_name):
        with self.lock:
            instrument = (self.sim_config_data or {}).get('arms', {}).get(arm_name, {}).get('instrument')
            if instrument:
                self.wrist_reference[arm_name] = list(instrument['q'])
                self.wrist_arm_reference[arm_name] = list(self.q_by_arm[arm_name])
                if self.official_models and arm_name in self.official_models:
                    geometry = official_tool_geometry(self.sim_config_data, self.official_models[arm_name], arm_name, self.q_by_arm[arm_name])
                    self.wrist_tip_reference[arm_name] = geometry['tip'].tolist()

    def solve_control(self, arm_name: str, target_tip: list[float], wrist_delta=None, grip=None, *, sample_time=None) -> dict:
        if not self.sim_config or not self.sim_config_data:
            return {"type": "sim_state_update", "success": False, "reason": "no_sim_config"}

        from .sim.kinematics import MultiArmSystem

        if not isinstance(target_tip, list) or len(target_tip) != 3 or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in target_tip):
            return {'type': 'control_error', 'reason': 'invalid_target'}
        if grip is not None and (not isinstance(grip, (float, int)) or not math.isfinite(grip) or not 0 <= grip <= 1):
            return {'type': 'control_error', 'reason': 'invalid_grip'}

        with self.lock:
            initial_q = self.q_by_arm.get(arm_name)
            if initial_q is None:
                return {"type": "sim_state_update", "success": False, "reason": "unknown_arm", "arm": arm_name}
            if self.use_official_urdf and self.official_models:
                model = self.official_models.get(arm_name)
                if model is None:
                    return {"type": "sim_state_update", "success": False, "reason": "unknown_arm_model", "arm": arm_name}
                rcm_point = self._rcm_point_for_arm(arm_name)
                instrument = self.sim_config_data['arms'][arm_name].get('instrument')
                now = time.monotonic() if sample_time is None else sample_time
                dt = min(1/12, max(0., now-self.control_times.get(arm_name,now-1/12)))
                self.control_times[arm_name] = now
                proposal = dict(instrument) if instrument else None
                wrist_error = None
                if instrument and wrist_delta is not None and arm_name not in self.wrist_reference:
                    # Initialize inline: begin_control also acquires this lock.
                    self.wrist_reference[arm_name] = list(instrument['q'])
                    self.wrist_arm_reference[arm_name] = list(initial_q)
                    self.wrist_tip_reference[arm_name] = official_tool_geometry(self.sim_config_data, model, arm_name, initial_q)['tip'].tolist()
                if instrument and wrist_delta is not None:
                    from .sim.wrist import solve_wrist
                    reference = self.wrist_reference.setdefault(arm_name, list(instrument['q']))
                    try:
                        new_q, wrist_error = solve_wrist(instrument, reference, wrist_delta)
                    except (ValueError, TypeError):
                        return {'type': 'control_error', 'reason': 'invalid_wrist'}
                    proposal['q'] = new_q
                if instrument and grip is not None:
                    proposal['gripper_opening'] = 1.0 - float(grip)
                ik_config = self.sim_config_data
                shaft_control = instrument is not None and wrist_delta is not None
                if shaft_control:
                    # Position commands refer to the control-start tool geometry.
                    # Actual bending must not induce arm motion to hold the tip.
                    ik_config = copy.deepcopy(self.sim_config_data)
                    ik_config['arms'][arm_name]['instrument']['q'] = self.wrist_reference[arm_name]
                stationary = (shaft_control
                    and np.allclose(target_tip, self.wrist_tip_reference[arm_name], atol=1e-9, rtol=0)
                    and np.allclose(initial_q, self.wrist_arm_reference[arm_name], atol=1e-12, rtol=0))
                reason = None
                fraction = 1.
                retries = []
                if stationary:
                    result = OfficialIKResult(True, np.asarray(initial_q), 0, 0.0)
                else:
                    start = np.asarray(initial_q)
                    origin = official_tool_geometry(ik_config,model,arm_name,start)["tip"]
                    distance = float(np.linalg.norm(np.asarray(target_tip)-origin))
                    first_fraction = .009/distance if distance > .009 else 1.
                    for scale in (1., .5, .25, .125):
                        fraction = first_fraction * scale
                        waypoint = origin + fraction * (np.asarray(target_tip)-origin)
                        result = solve_official_position_ik(
                            ik_config,model,arm_name,start,waypoint,rcm_point,self._rcm_weight(),
                            damping=.012,tolerance=.001,
                        )
                        reason = validate_control_step(ik_config,model,arm_name,start,result,waypoint,rcm_point,dt)
                        if reason is None:
                            if fraction == 1. or np.any(result.q != start):
                                break
                            reason = "no_progress"
                        retries.append(reason)
                if reason is None:
                    self.q_by_arm[arm_name] = result.q.tolist()
                    if proposal:
                        instrument.update(proposal)
                state = self.sim_state()
                state["type"] = "sim_state_update"
                state["ik"] = {
                    "arm": arm_name,
                    "model": "official_urdf",
                    "success": reason is None and fraction == 1.,
                    "accepted": reason is None,
                    "step_fraction": fraction if reason is None else 0.,
                    "reason": reason,
                    "retry_reasons": retries,
                    "iterations": result.iterations,
                    "residual_norm": result.residual_norm,
                    "rcm_active": rcm_point is not None,
                    "wrist_orientation_error_rad": wrist_error,
                    "position_control": "shaft_reference_rcm" if shaft_control else "tip",
                    "arm_held_for_wrist": stationary,
                }
                return state

            system = MultiArmSystem(self.sim_config_data)
            rcm_cfg = self.sim_config_data.get("rcm", {}).get(arm_name, {})
            rcm_point = self._rcm_point_for_arm(arm_name) or rcm_cfg.get("position")
            result = solve_position_ik(
                system=system,
                arm_name=arm_name,
                initial_q=initial_q,
                target_tip=target_tip,
                rcm_point=rcm_point,
                rcm_weight=self._rcm_weight(),
            )
            self.q_by_arm[arm_name] = [float(item) for item in result.q]
            state = self.sim_state()
            state["type"] = "sim_state_update"
            state["ik"] = {
                "arm": arm_name,
                "success": result.success,
                "iterations": result.iterations,
                "residual_norm": result.residual_norm,
                "rcm_active": rcm_point is not None,
            }
            return state

    def set_runtime_rcm_from_current(self) -> dict:
        if not self.sim_config or not self.sim_config_data:
            return {"type": "sim_state_update", "success": False, "reason": "no_sim_config"}

        with self.lock:
            offset = self._rcm_offset()
            arms = self._rcm_arms()
            points: dict[str, list[float]] = {}
            if self.use_official_urdf and self.official_models:
                for arm_name in arms:
                    q = self.q_by_arm.get(arm_name)
                    model = self.official_models.get(arm_name)
                    if q is None or model is None:
                        continue
                    geometry = official_tool_geometry(self.sim_config_data, model, arm_name, q)
                    point = geometry["arm_end"] + geometry["shaft_direction"] * offset
                    calibrated = self.sim_config_data.get("rcm", {}).get(arm_name, {})
                    if (
                        calibrated.get("calibrated")
                        and calibrated.get("position") is not None
                        and not self._rcm_inside_abdomen(point)
                    ):
                        point = np.asarray(calibrated["position"], dtype=float)
                    points[arm_name] = [float(item) for item in point]
            else:
                from .sim.kinematics import MultiArmSystem

                system = MultiArmSystem(self.sim_config_data)
                states = system.compute_state(self.q_by_arm)
                for arm_name in arms:
                    state = states.get(arm_name)
                    if state is None:
                        continue
                    point = state.flange_transform[:3, 3] + state.shaft_direction * offset
                    points[arm_name] = [float(item) for item in point]

            self.runtime_rcm_by_arm = points
            state = self.sim_state()
            state["type"] = "sim_state_update"
            state["rcm_update"] = {
                "success": bool(points),
                "offset_from_arm_end_m": offset,
                "points": points,
                "ellipsoid_constrained_arms": [
                    arm_name
                    for arm_name in points
                    if self.sim_config_data.get("rcm", {}).get(arm_name, {}).get("calibrated")
                ],
            }
            return state

    def _load_official_models(self) -> dict[str, object]:
        if not self.use_official_urdf or not self.sim_config_data:
            return {}
        models = {}
        cache = {}
        for arm_name, arm_cfg in self.sim_config_data.get("arms", {}).items():
            if not arm_cfg.get("enabled", True):
                continue
            urdf_path = arm_urdf_path(self.sim_config_data, arm_name)
            if urdf_path not in cache:
                cache[urdf_path] = parse_urdf(urdf_path)
            models[arm_name] = cache[urdf_path]
        return models

    def _rcm_offset(self) -> float:
        runtime = self.rcm_config_data.get("runtime_rcm", {})
        return float(runtime.get("offset_from_arm_end_m", runtime.get("offset_from_tip_m", 0.4)))

    def _rcm_weight(self) -> float:
        return float(self.rcm_config_data.get("ik", {}).get("rcm_weight", 0.35))

    def _rcm_arms(self) -> list[str]:
        runtime = self.rcm_config_data.get("runtime_rcm", {})
        configured = runtime.get("arms")
        if configured:
            return [str(item) for item in configured]
        if not self.sim_config_data:
            return []
        return [
            name
            for name, cfg in self.sim_config_data.get("arms", {}).items()
            if cfg.get("enabled", True)
        ]

    def _rcm_point_for_arm(self, arm_name: str) -> list[float] | None:
        return self.runtime_rcm_by_arm.get(arm_name)

    def _rcm_inside_abdomen(self, point: list[float] | np.ndarray) -> bool:
        abdomen = (self.sim_config_data or {}).get("abdomen")
        if not abdomen or abdomen.get("model_type") != "ellipsoid":
            return True
        center = np.asarray(abdomen["pose_in_world"]["translation"], dtype=float)
        radii = np.asarray(abdomen["ellipsoid_radii"], dtype=float)
        normalized = (np.asarray(point, dtype=float) - center) / radii
        value = float(np.sum(normalized ** 2))
        tolerance = float(
            (self.rcm_config_data or {})
            .get("calibrated_selection", {})
            .get("ellipsoid_tolerance", 1.0e-8)
        )
        return value <= 1.0 + tolerance


class WebXRHandler(BaseHTTPRequestHandler):
    state: WebXRState

    def do_GET(self) -> None:
        if self.path == "/ws":
            self._handle_websocket()
            return
        if self.path == "/status":
            self._send_json(self.state.status())
            return
        if self.path == "/sim_state":
            self._send_json(self.state.sim_state())
            return
        self._serve_static()

    def log_message(self, fmt: str, *args) -> None:
        print(f"{self.address_string()} - {fmt % args}", file=sys.stderr)

    def _serve_static(self) -> None:
        request_path = self.path.split("?", 1)[0]
        if request_path.startswith("/assets/solid_tools/"):
            data = self.state.solid_tool_assets.get(request_path)
            if data is None:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "model/stl")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        if request_path in ("", "/"):
            request_path = "/index.html"
        if request_path.startswith("/assets/jaka_description/"):
            self._serve_jaka_description_asset(request_path)
            return
        if request_path.startswith("/assets/grip_urdf/"):
            self._serve_jaka_description_asset(request_path, ROOT / "grip_urdf", "/assets/grip_urdf/")
            return
        relative = Path(request_path.lstrip("/"))
        if ".." in relative.parts:
            self.send_error(403)
            return

        path = WEB_ROOT / relative
        if not path.is_file():
            self.send_error(404)
            return

        content_type = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _serve_jaka_description_asset(self, request_path: str, asset_root=JAKA_DESCRIPTION_ROOT, prefix="/assets/jaka_description/") -> None:
        relative = Path(request_path.removeprefix(prefix))
        if ".." in relative.parts:
            self.send_error(403)
            return

        path = (asset_root / relative).resolve()
        if not path.is_relative_to(asset_root.resolve()):
            self.send_error(403)
            return
        if not path.is_file():
            self.send_error(404)
            return

        content_type = "model/stl" if path.suffix.lower() == ".stl" else (
            mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        )
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, data: dict) -> None:
        payload = json.dumps(data, separators=(",", ":")).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _handle_websocket(self) -> None:
        key = self.headers.get("Sec-WebSocket-Key")
        upgrade = self.headers.get("Upgrade", "").lower()
        if not key or upgrade != "websocket":
            self.send_error(400, "Expected WebSocket upgrade")
            return

        self.send_response(101, "Switching Protocols")
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept_key(key))
        self.end_headers()

        client_ip, client_port = self.client_address
        self.state.register_client(self.connection)
        try:
            send_json(self.connection, {"type": "server_status", **self.state.status()})
            while True:
                frame = read_frame(self.rfile)
                if frame is None:
                    return
                opcode, payload = frame
                if opcode == 0x8:
                    return
                if opcode == 0x9:
                    continue
                if opcode != 0x1:
                    continue

                decoded = json.loads(payload.decode("utf-8"))
                if not isinstance(decoded, dict):
                    continue
                if decoded.get("type") == "sim_set_rcm_from_current":
                    exclude = self.connection if decoded.get("broadcast_self", True) is False else None
                    self.state.broadcast_json(self.state.set_runtime_rcm_from_current(), exclude=exclude)
                    continue
                if decoded.get('type') == 'sim_begin_control':
                    self.state.begin_control(str(decoded.get('arm', '')))
                    continue
                if decoded.get('type') == 'training_reset' and hasattr(self.state, 'reset_task'):
                    update = self.state.reset_task()
                    update['type'] = 'sim_state_update'
                    self.state.broadcast_json(update)
                    continue
                if decoded.get("type") == "sim_control":
                    arm_name = str(decoded.get("arm", ""))
                    target = decoded.get("target_tip")
                    if isinstance(target, list) and len(target) == 3:
                        exclude = self.connection if decoded.get("broadcast_self", True) is False else None
                        self.state.broadcast_json(self.state.solve_control(arm_name, target, decoded.get('wrist_delta'), decoded.get('grip')), exclude=exclude)
                    continue
                packet = PicoPacket.from_mapping(decoded)
                self.state.update_packet(packet, client_ip, client_port)

                if packet.packet_type == "pose":
                    latest = self.state.latest
                    if latest is not None:
                        print(format_packet(latest.packet), flush=True)
                        print(f"webxr_remote={client_ip}:{client_port}", flush=True)
                        print("-" * 100, flush=True)
        except (ConnectionError, OSError, WebSocketError, json.JSONDecodeError):
            return
        finally:
            self.state.unregister_client(self.connection)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve WebXR pose capture page and receive controller data.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host.")
    parser.add_argument("--port", type=int, default=8443, help="HTTPS/WSS port.")
    parser.add_argument("--cert", default="certs/webxr_cert.pem", help="TLS certificate path.")
    parser.add_argument("--key", default="certs/webxr_key.pem", help="TLS private key path.")
    parser.add_argument("--http", action="store_true", help="Serve plain HTTP. WebXR usually requires HTTPS on headsets.")
    parser.add_argument("--stale-after", type=float, default=1.0, help="Seconds without packets before disconnected.")
    parser.add_argument("--sim-config", default="configs/jaka_multi_arm.yaml", help="Simulation config served to WebXR visualization.")
    parser.add_argument("--joint-state", default=None, help="Optional joint-state YAML for initial robot pose.")
    parser.add_argument("--rcm-config", default="configs/rcm_constraints.yaml", help="Runtime RCM constraint parameter YAML.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    WebXRHandler.state = WebXRState(
        stale_after_s=args.stale_after,
        sim_config=args.sim_config,
        joint_state=args.joint_state,
        rcm_config=args.rcm_config,
    )
    server = ThreadingHTTPServer((args.host, args.port), WebXRHandler)

    scheme = "http"
    if not args.http:
        cert = Path(args.cert)
        key = Path(args.key)
        if not cert.exists() or not key.exists():
            print(
                f"Missing TLS certificate. Generate one first, for example:\n"
                f"  openssl req -x509 -newkey rsa:2048 -nodes -keyout {key} -out {cert} "
                f"-days 365 -subj '/CN=pico-webxr.local'",
                file=sys.stderr,
            )
            return 2
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certfile=str(cert), keyfile=str(key))
        server.socket = context.wrap_socket(server.socket, server_side=True)
        scheme = "https"

    print(f"Serving WebXR page at {scheme}://{args.host}:{args.port}", file=sys.stderr)
    print("Open this URL from the Pico browser using the PC LAN IP.", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
