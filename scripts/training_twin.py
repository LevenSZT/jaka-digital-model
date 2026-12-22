#!/usr/bin/env python3
"""Rigid ring-training scene, desktop or Pico, with a simulated proxy gripper."""
import argparse
import os
from pathlib import Path
import ssl
import sys
from http.server import ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.desktop_twin import DesktopHandler
from pico_teleop.sim.training_state import TrainingState


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8081)
    parser.add_argument('--https', action='store_true', help='Use existing certs/webxr certificate for Pico')
    args = parser.parse_args()
    os.chdir(ROOT)
    try:
        state = TrainingState(sim_config='configs/jaka_multi_arm_official.yaml',
                              joint_state='Jaka-sim/dual_robot_joint_state.yaml', rcm_config='configs/rcm_constraints.yaml')
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    DesktopHandler.state = state
    with ThreadingHTTPServer((args.host,args.port),DesktopHandler) as server:
        if args.https:
            context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain('certs/webxr_cert.pem','certs/webxr_key.pem')
            server.socket=context.wrap_socket(server.socket,server_side=True)
        scheme='https' if args.https else 'http'
        print(f'Desktop: {scheme}://{args.host}:{args.port}/',flush=True)
        print(f'Pico: {scheme}://PC_LAN_IP:{args.port}/index.html (requires --https --host 0.0.0.0)',flush=True)
        print('Proxy jaws: simulated contact model; original jaw transmission is not calibrated.',flush=True)
        state.start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            state.close()


if __name__ == '__main__':
    raise SystemExit(main())
