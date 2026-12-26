"""Local guided jaw commands. Motion follows the independently validated C7 plans."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import selector32  # configure the experiment imports
from training import Training, rigid_result, save, lab24, check, HERE as TRAINING
from scripts.lab_api import action
from archive32 import recent, persist, playback

HERE = Path(__file__).resolve().parent
TASKS = ('C7-BA01', 'C7-arc07')


def command(lab, msg):
    lane, phase, _ = lab.timeline[lab.index]
    required = {'close': 'clamp', 'open': 'release'}.get(phase, 'advance')
    if msg.get('action') != required:
        raise ValueError('Unexpected command at ' + phase)
    if required == 'advance':
        return
    entry = dict(ms=lab.ms, lane=lane, action=required)
    if phase == 'close':
        percent = msg.get('percent')
        if type(percent) is not int or not 0 <= percent <= 100:
            raise ValueError('Expected integer closure percentage')
        entry['percent'] = percent
        # Scale the position set point, never the contact forces or object pose.
        # At 100% retain the exact original floating-point commands.
        for i in range(lab.index, len(lab.timeline)):
            side, name, moves = lab.timeline[i]
            if side != lane or name == 'open':
                break
            lab.timeline[i] = (side, name, [(node, target*(percent/100), dt)
                                            for node, target, dt in moves])
    lab.inputs.append(entry)


def operate(bank, msg, root=None):
    if not isinstance(msg, dict) or not isinstance(msg.get('token'), (str, type(None))):
        raise ValueError('Invalid request')
    if msg.get('action') == 'start':
        if msg.get('key') not in TASKS:
            raise ValueError('Unknown plan')
        old = getattr(bank, 'labs', {}).get(msg.get('token'))
        if old and not old.done and old.ms:
            if type(msg.get('revision')) is not int or msg['revision'] != old.revision:
                raise LookupError('Stale reset')
            if root is not None:
                persist(root, old)
        data = action(bank, msg)
        lab = bank.labs[data['token']]
        lab.inputs = []
        lab.scene = {k:data[k] for k in ('stages','plan','targets','root','key')}
        lab.display = []
    else:
        lab = getattr(bank, 'labs', {}).get(msg.get('token'))
        if (lab is None or lab.done or type(msg.get('revision')) is not int
                or msg['revision'] != lab.revision):
            raise LookupError('Stale command')
        command(lab, msg)
        try:
            data = action(bank, dict(msg, action='next'))
        except Exception:
            # Never continue from an incomplete integration.
            del bank.labs[msg['token']]
            raise
    lab.display.extend(data['frames'])
    data['inputs'] = lab.inputs.copy()
    if data['done']:
        result = rigid_result(lab)
        result.update(key=lab.key+' / 手动', inputs=lab.inputs.copy(), guided=True)
        data['assessment'] = result
        if root is not None:
            result['recording'] = persist(root, lab, result)
    return data


class Operator(Training):
    def do_GET(self):
        if not self.valid():
            return self.send_error(403)
        route = urlsplit(self.path).path
        if route == '/guided' or route.startswith('/guided/'):
            if not self._lab_allowed():
                return self.send_error(403)
            try:
                root = self.server.root
                return self.send(recent(root) if route == '/guided' else playback(root,route[8:]))
            except (ValueError, OSError):
                return self.send_error(404)
        if route == '/':
            html = (TRAINING/'portal.html').read_text(encoding='utf8')
            link = """<section style="background:#124d52;color:white;margin:16px 0">
            <a id="manual" href="/manual" style="color:white;font-size:19px;font-weight:bold">
            手动夹持训练　→</a>　套环与弧形件 · 选择夹合量，控制夹取与释放</section>"""
            html = html.replace('<main>', '<main>'+link).replace(
                '第 31 阶段离线实验　／　临界工况 ', '第 32 阶段离线实验　／　新工况 ').replace(
                "数据缺失或迟到时拒绝执行 '+t.rejected+' 次", "多特征选择器仅供离线对照")
            return self.send(html.encode(), 'text/html')
        if route in ('/manual','/manual.js'):
            page = route == '/manual'
            path = HERE/('manual.html' if page else 'manual.js')
            return self.send(path.read_bytes(), 'text/html' if page else 'application/javascript')
        return super().do_GET()

    def do_POST(self):
        if self.path != '/manual/action':
            return super().do_POST()
        if not self._lab_allowed():
            return self.send_error(403)
        try:
            n = int(self.headers.get('Content-Length','0'))
            if not 0 < n <= 512 or self.headers.get_content_type() != 'application/json':
                raise ValueError('Invalid body')
            msg = json.loads(self.rfile.read(n))
            with self.lab_lock:
                if not hasattr(self.server, 'manual'):
                    self.server.manual = SimpleNamespace()
                data = operate(self.server.manual, msg, self.server.root)
                if data['done']:
                    save(self.server.root, data['assessment'])
        except (ValueError, LookupError, TypeError):
            return self.send_error(409)
        self.send(data)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('--port', type=int, default=0)
    args = ap.parse_args()
    lab24.serve(args.root.resolve(), args.port, Operator, check)
