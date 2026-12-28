"""Loopback-only incremental station with per-tab revisions and read-only replays."""
from collections import OrderedDict
from hashlib import sha256
from pathlib import Path
from secrets import token_hex
from urllib.parse import urlsplit
import argparse
import json
import sys

from xyz33 import HERE, Cartesian, Rejected

sys.path.insert(0,str(HERE.parent/'patch_operator'))
from operator32 import Operator, TRAINING, lab24, check
from training import score, save
from archive32 import persist, recent, playback


def dispatch(root, sessions, msg, factory=Cartesian):
    if not isinstance(msg,dict) or type(msg.get('action')) is not str:
        raise ValueError('Invalid request')
    cmd=msg['action']
    token=msg.get('token')
    if token is not None and type(token) is not str:
        raise ValueError('Invalid session')
    c=sessions.get(token)
    if cmd!='start' or c:
        if not c or type(msg.get('revision')) is not int or msg['revision']!=c.revision:
            raise LookupError('Stale command')
    folder=root/'xyz'
    folder.mkdir(exist_ok=True)
    extra={}
    if cmd=='start':
        new=factory.create(msg) if hasattr(factory,'create') else factory()
        if c:
            if not c.done and c.revision:
                persist(folder,c)
            del sessions[token]
        if len(sessions)>=3:
            old=next(iter(sessions))
            prior=sessions[old]
            if not prior.done and prior.revision:
                persist(folder,prior)
            del sessions[old]
        token=token_hex(16)
        c=sessions[token]=new
        frames=c.display.copy()
        extra=dict(scene=c.scene,targets={k:v.tolist() for k,v in c.target().items()})
    else:
        sessions.move_to_end(token)
        try:
            before=len(c.inputs)
            if c.scene.get('servo37'):
                if cmd!='advance':
                    raise Rejected('此工位只接受策略单步指令')
                frames=c.advance()
            elif cmd=='go' and hasattr(c,'waypoint'):
                frames=c.waypoint(msg.get('goal'))
            else:
                frames=c.attempt(cmd,msg.get('delta') if cmd in ('move','yaw') else None)
        except Rejected as exc:
            return dict(rejected=str(exc),revision=c.revision)
        extra['entry']=c.inputs[-1]
        if len(c.inputs)-before>1:
            extra['entries']=c.inputs[before:]
        if c.done:
            r=c.result
            trace=sha256(json.dumps(c.inputs,sort_keys=True).encode()).hexdigest()
            result=score('xyz',c.key,r['checks'],r['passed'],r['error_mm'],c.ms,
                         trace=trace,hold=r['hold'],lift_mm=r['lift_mm'])
            if 'rings' in r:
                result.update(rings=r['rings'],posts=r['posts'],first=r['first'])
            result['recording']=persist(folder,c,result)
            save(root,result)
            extra['assessment']=result
    if c.scene.get('pair') or c.scene.get('arc36'):
        extra.update(lane=c.lane,first=c.first,posts=c.posts,
                     targets={k:v.tolist() for k,v in c.target().items()})
    return dict(token=token,revision=c.revision,state=c.state,frames=frames,
                tip=c.tip(c.q).tolist(),**extra)


class Station(Operator):
    factory=Cartesian
    title='XYZ 自主套环'

    def do_GET(self):
        if not self.valid():
            return self.send_error(403)
        route=urlsplit(self.path).path
        if route=='/':
            html=(TRAINING/'portal.html').read_text(encoding='utf8')
            links="""<section style="background:#124d52;color:white;margin:14px 0">
            <a id="xyz" href="/xyz" style="color:white;font-size:20px;font-weight:bold">XYZ 自主套环　→</a>
            　C7 左臂 · 位移控制与碰撞预检　
            <a href="/manual" style="color:#a6fae8">引导式夹持训练</a></section>"""
            links=links.replace('XYZ 自主套环',self.title)
            if getattr(self,'arc_link',False):
                links=links.replace('</section>','<p><a id="arc36" href="/xyz?task=arc" '
                    'style="color:white;font-size:20px;font-weight:bold">左臂双弧件 · XYZ 与偏航　→</a>'
                    '　绿件先行 · 落点与方向验收</p></section>')
            if getattr(self,'servo_link',False):
                links=links.replace('</section>','<p><a id="servo37" href="/xyz?task=servo" '
                    'style="color:white;font-size:20px;font-weight:bold">双弧件闭环对照实验　→</a>'
                    '　固定角度 / 状态反馈 · 可复现随机工况</p></section>')
            if getattr(self,'sensor_link',False):
                links=links.replace('</section>','<p><a id="sensor38" href="/xyz?task=sensor" '
                    'style="color:white;font-size:20px;font-weight:bold">传感器与中断恢复实验　→</a>'
                    '　噪声 / 延迟 / 丢帧 · 采样与保护</p></section>')
            html=html.replace('<main>','<main>'+links).replace("types={ring:", "types={xyz:'自主套环',ring:")
            html=html.replace('<option value="ring">','<option value="xyz">自主套环</option><option value="ring">')
            if getattr(self,'arc_link',False):
                html=html.replace('自主套环','XYZ 训练')
            return self.send(html.encode(),'text/html')
        if route=='/study':
            return self.send({})
        if route in ('/xyz','/xyz.js'):
            file='xyz.html' if route=='/xyz' else 'xyz.js'
            return self.send((HERE/file).read_bytes(),'text/html' if route=='/xyz' else 'application/javascript')
        if route=='/xyz/history' or route.startswith('/xyz/history/'):
            if not self._lab_allowed():
                return self.send_error(403)
            folder=self.server.root/'xyz'
            try:
                return self.send(recent(folder) if route=='/xyz/history' else playback(folder,route[13:]))
            except (ValueError,OSError):
                return self.send_error(404)
        return super().do_GET()

    def do_POST(self):
        if self.path!='/xyz/action':
            return super().do_POST()
        if not self._lab_allowed():
            return self.send_error(403)
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=512 or self.headers.get_content_type()!='application/json':
                return self.send_error(400)
            msg=json.loads(self.rfile.read(n))
            with self.lab_lock:
                if not hasattr(self.server,'cartesian'):
                    self.server.cartesian=OrderedDict()
                data=dispatch(self.server.root,self.server.cartesian,msg,self.factory)
        except (ValueError,LookupError,TypeError):
            return self.send_error(409)
        self.send(data)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--port',type=int,default=0)
    args=ap.parse_args()
    lab24.serve(args.root.resolve(),args.port,Station,check)
