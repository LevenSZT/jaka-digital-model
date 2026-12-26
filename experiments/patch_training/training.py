"""Local C7 training portal. Existing physics engines retain their own pass criteria."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
from threading import RLock
from urllib.parse import urlsplit
from uuid import uuid4

from boundary import HERE, read, digest, dump
from bench30 import RecoveryStation, check, Recovery, worker, lab24
from station import locate, PRESETS
from scripts.desktop_twin import DesktopHandler

WEB = HERE.parents[1]/'webxr'
PUBLIC = {'/lab.js','/lab_editor.js','/lab_view.js'}


def prepare(root, source):
    if source.resolve()==root.resolve():
        raise ValueError('Separate output required')
    hashes = read(source/'manifest.json')['files']
    # Only the locked reference trajectories, station presets and models.
    for key in ('protocol.json','standby.json','design.json','models','records'):
        src = source/key
        dest = root/key
        if dest.exists():
            raise FileExistsError(dest)
        for p in [src] if src.is_file() else src.rglob('*'):
            if p.is_file() and hashes[p.relative_to(source).as_posix()] != digest(p):
                raise ValueError('Modified station input')
        if src.is_dir():
            shutil.copytree(src,dest)
        else:
            shutil.copyfile(src,dest)
    check(root)


def score(task, key, checks, passed, error, ms, **details):
    """A diagnostic fraction, never a new threshold or an operator skill score."""
    if not checks or any(type(v) is not bool for v in checks.values()):
        raise ValueError('Missing checks')
    if bool(passed) != all(checks.values()):
        raise ValueError('Conflicting task verdict')
    if not 0 <= error < float('inf') or ms <= 0:
        raise ValueError('Invalid task result')
    return dict(task=task, key=key, passed=bool(passed), error_mm=error, time_ms=ms,
                count=sum(checks.values()), total=len(checks), checks=checks,
                created=datetime.now().astimezone().isoformat(timespec='seconds'), **details)


def rigid_result(lab):
    if not lab.done or lab.result is None:
        raise ValueError('Unfinished rigid run')
    r = lab.result
    return score('arc' if lab.arc else 'ring',lab.key,r['checks'],r['passed'],
                 max(r['errors']),lab.ms, errors=r['errors'],yaw=r['yaw'],
                 hold=lab.retained(), lift_mm=lab.lift, incidents=r['issues'],
                 layout_mm=lab.plan.get('layout_mm'), trace=r['trace_hash'])


def flex_result(root, key, jid):
    idx,path,log = locate(root,key,jid)
    r = read(path/'result.json')
    checks = dict(r['checks'],geometry=read(path/'audit.json')['passed'],
                  target=r['final_offset_mm']<=5.)
    if r['steps'] != 45250 or r['dt'] != .0001 or r['passed'] != all(r['checks'].values()):
        raise ValueError('Incomplete flex run')
    return score('flex',key,checks,idx['qualified'],r['final_offset_mm'],4525,
                 action=log['event'].get('recovery',{}).get('method','primary'),
                 stable100=idx['stable'],trace=idx['physics'],job=jid)


def save(root, result):
    dest = root/'scores'
    dest.mkdir(exist_ok=True)
    dump(dest/(uuid4().hex+'.json'),result)


def history(root):
    scores = sorted([read(p) for p in (root/'scores').glob('*.json')],
                    key=lambda x:x['created'],reverse=True)
    # Built-in replays do not count as newly completed tasks.
    return dict(scores=scores)


def page(name):
    if name=='flex':
        html = RecoveryStation.html.read_text(encoding='utf8')
        return html.replace('<header>', '<header><a style="color:white" href="/">‹ 返回训练中心</a>',1)
    html = (WEB/'lab.html').read_text(encoding='utf8')
    nav = '<header><a href="/">‹ 返回训练中心</a><b>刚体操作</b><a href="/flex">柔性片放置</a><span>本机仿真　/　MuJoCo · 1 ms</span></header>'
    html = re.sub('<header>.*?</header>',nav,html,count=1,flags=re.S)
    if name=='arc':
        html = html.replace('<option value="arc">','<option selected value="arc">')
    return html


class Training(RecoveryStation):
    script = Path(__file__).resolve()
    lab_lock = RLock()
    plan_lock = RLock()
    _lab_allowed = DesktopHandler._lab_allowed

    def do_GET(self):
        if not self.valid():
            return self.send_error(403)
        route = urlsplit(self.path).path
        if route=='/':
            return self.send((HERE/'portal.html').read_bytes(),'text/html')
        if route=='/scores':
            return self.send(history(self.server.root))
        if route=='/study':
            f = self.server.root/'summary.json'
            return self.send(read(f) if f.is_file() else {})
        if route in ('/arc','/ring','/flex'):
            return self.send(page(route[1:]).encode(),'text/html')
        if route in PUBLIC:
            source = (WEB/route[1:]).read_text(encoding='utf8')
            if route=='/lab.js':
                source = source.replace('try{scene=viewer',"""$('rings').hidden=$('task').value==='arc';
$('arcs').hidden=!$('rings').hidden;
try{scene=viewer""")
            return self.send(source.encode(),'application/javascript')
        if self.path.startswith('/lab/scene/'):
            return DesktopHandler.do_GET(self)
        if route=='/app.js':
            js = self.js.read_text(encoding='utf8').replace('离线实验台　 30','训练中心　 31')
            return self.send((lab24.renderer()+js).encode(),'application/javascript')
        return super().do_GET()

    def _send_json(self,data):
        if data.get('done'):
            result = rigid_result(self.server.labs[data['token']])
            save(self.server.root,result)
            data['assessment']=result
        self.send(data)

    def do_POST(self):
        if self.path=='/lab/action':
            # Keep the session alive until its score has been captured.
            with self.lab_lock:
                return DesktopHandler._lab_action(self)
        return super().do_POST()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--port',type=int,default=0)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--prepare',type=Path)
    mode.add_argument('--job',nargs=2)
    args = ap.parse_args()
    root = args.root.resolve()
    if args.prepare:
        root.mkdir(exist_ok=True,parents=True)
        prepare(root,args.prepare.resolve())
    elif args.job:
        jid,key = args.job
        if not re.fullmatch('[0-9a-f]{16}',jid) or key not in Training.presets:
            raise ValueError('Invalid job')
        check(root)
        worker(root,jid,key,recovery=Recovery())
        save(root,flex_result(root,key,jid))
    else:
        lab24.serve(root,args.port,Training,check)
