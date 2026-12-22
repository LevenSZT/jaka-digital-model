#!/usr/bin/env python3
"""Run the robot twin on a desktop browser without a Pico or TLS certificate."""
import argparse
import json
import os
from pathlib import Path
import sys
from threading import Lock
from http.server import ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pico_teleop.webxr_server import WebXRHandler, WebXRState


class DesktopHandler(WebXRHandler):
    ring_lock = Lock()
    lab_lock = Lock()
    plan_lock = Lock()

    def do_POST(self):
        if self.path == '/lab/action':
            return self._lab_action()
        if self.path not in ('/ring/action','/needle/action'):
            return self.send_error(404)
        if self.headers.get('Content-Type') != 'application/json' or self.headers.get('X-Ring-Client') != 'desktop':
            return self.send_error(415)
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 512:
                return self.send_error(400)
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict) or request.get('action') not in ('state','next','close','open','settle','reset','layout'):
                return self.send_error(400)
            if request['action']=='layout' and request.get('layout') not in ('nominal','shift'):
                return self.send_error(400)
            yaw = request.get('yaw',0)
            if type(yaw) is not int or yaw not in (-20,0,20):
                return self.send_error(400)
        except (ValueError, UnicodeError):
            return self.send_error(400)
        with self.ring_lock:
            try:
                from scripts.desktop_ring import DesktopRing
                task = self.path.split('/')[1]
                if not hasattr(self.server, task):
                    setattr(self.server,task,DesktopRing(needle_yaw=0 if task=='needle' else None))
                ring = getattr(self.server,task)
                if request['action'] != 'state':
                    if request.get('revision') != ring.revision:
                        return self.send_error(409)
                    if request['action']=='layout':
                        updated = DesktopRing(request['layout'],yaw if task=='needle' else None)
                        updated.revision = ring.revision+1
                        setattr(self.server,task,updated)
                        ring = updated
                    else:
                        ring.apply(request['action'])
                response = ring.snapshot()
            except ImportError:
                return self.send_error(503, 'Install requirements-physics.txt in the project environment')
            except ValueError:
                return self.send_error(400, 'Invalid simulation state or action')
        self._send_json(response)

    def _lab_allowed(self):
        addr = self.headers.get('Host', '')
        return (self.client_address[0] == '127.0.0.1'
                and addr in (f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}')
                and self.headers.get('Origin', 'http://' + addr) == 'http://' + addr
                and self.headers.get('X-Lab') == 'desktop')

    def _lab_action(self):
        if not self._lab_allowed():
            return self.send_error(403)
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if self.headers.get_content_type() != 'application/json' or not 0 < length <= 512:
                return self.send_error(400)
            msg = json.loads(self.rfile.read(length))
            from scripts.lab_api import action
            from scripts.lab_layout import Rejected
            try:
                prepared = None
                if isinstance(msg, dict) and msg.get("action") == "plan":
                    # Keep unrelated playback sessions responsive during FCL checks.
                    from scripts.lab_api import prepare
                    with self.plan_lock:
                        prepared = prepare(msg)
                with self.lab_lock:
                    data = action(self.server, msg, prepared)
            except Rejected as exc:
                data = {"rejected": str(exc)}
            self._send_json(data)
        except ImportError:
            self.send_error(503, 'Missing physics dependencies')
        except LookupError:
            self.send_error(409, 'Expired or stale simulation')
        except (ValueError, TypeError, UnicodeError):
            self.send_error(400, 'Invalid input or model mismatch')

    def do_GET(self):
        if self.path.startswith('/lab/scene/'):
            if not self._lab_allowed():
                return self.send_error(403)
            from scripts.dual_lab import library, object_offsets
            from scripts.lab_display import scene, arm_scene
            key = self.path.removeprefix('/lab/scene/')
            if key != 'arms' and key not in library()['xmls'] and not object_offsets(key):
                return self.send_error(404)
            with self.lab_lock:
                payload = arm_scene() if key == 'arms' else scene(key)
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Encoding', 'gzip')
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.path == '/ring/available':
            return self._send_json({'available': True})
        if self.path.split('?', 1)[0] == '/':
            query = '?' + self.path.split('?', 1)[1] if '?' in self.path else ''
            self.path = '/desktop.html' + query
        super().do_GET()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--open-lab', action='store_true', help='Open the local dual-arm lab')
    args = parser.parse_args()
    if args.open_lab and args.host != '127.0.0.1':
        parser.error('--open-lab requires 127.0.0.1')
    os.chdir(ROOT)
    DesktopHandler.state = WebXRState(
        sim_config='configs/jaka_multi_arm_official.yaml',
        joint_state='Jaka-sim/dual_robot_joint_state.yaml',
        rcm_config='configs/rcm_constraints.yaml',
    )
    with ThreadingHTTPServer((args.host, args.port), DesktopHandler) as server:
        print(f'Desktop twin: http://{args.host}:{server.server_port}/', flush=True)
        if args.host == '127.0.0.1':
            url = f'http://127.0.0.1:{server.server_port}/lab.html'
            print(f'Dual arm lab: {url}', flush=True)
            if args.open_lab:
                import webbrowser
                webbrowser.open(url)
        print('Mouse drag: orbit; wheel: zoom; Start Demo: animate; Stop: stop demo/recording.', flush=True)
        print('No headset or TLS certificate required. Ctrl+C exits.', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
