"""Local C7 experiment UI. A dedicated subprocess runs each fresh MuJoCo trial."""
import argparse
import csv
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from protocol import HERE, ROOT, digest, dump, matrix, read
from run_timing import run, folder, reference, config
from render import bundle, geometry, build, arm_scene, right_tool, V

PRESETS={k:c for k,c in matrix().items() if c['family'] in ('delay','fault','ablation')}
LOCK=threading.Lock()
active={}


def worker(root,job,c):
    import study
    original=study.motion_steps
    tick=0
    def step(*a,**kw):
        nonlocal tick
        # UI controls the offline simulation clock, never changes the solver dt.
        while (job/'pause').exists():
            dump(job/'progress.json',dict(tick=tick,paused=True))
            if (job/'step').exists():
                (job/'step').unlink()
                break
            time.sleep(.18)
        yield from original(*a,**kw)
        tick+=1
        if tick%5==0:
            dump(job/'progress.json',dict(tick=tick,paused=False))
    config(root)
    for name in ('protocol.json','cases.csv'):
        shutil.copyfile(root/name,job/name)
    # Reuse only the fully checked reference for validation. Run this policy from tick 0.
    base=reference(c)
    shutil.copytree(folder(root,base),folder(job,base))
    study.motion_steps=step
    try:
        trial=run(job,c,{})
    finally:
        study.motion_steps=original
    dump(job/'done.json',dict(id=job.name,key=c['id'],tick=tick,path=trial.name))


def launch(root,key,paused=False,*,presets=PRESETS,worker_path=HERE/'lab24.py'):
    if key not in presets:
        raise ValueError('Unknown case')
    with LOCK:
        if any(p.poll() is None for p in active.values()):
            raise ValueError('计算进行中，请等待或重置')
        jid=uuid.uuid4().hex[:16]
        job=root/'browser'/jid
        job.mkdir(parents=True)
        if paused:
            (job/'pause').touch()
        dump(job/'request.json',dict(id=jid,key=key))
        with (job/'worker.log').open('wb') as f:
            proc=subprocess.Popen([sys.executable,'-B',str(worker_path),str(root),'--job',jid,key],
                     cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
                     creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        active[jid]=proc
        return jid


def locate(root,key,jid):
    if key not in PRESETS:
        raise ValueError('unknown preset')
    if jid!='archive':
        if not re.fullmatch('[0-9a-f]{16}',jid):
            raise ValueError('invalid job')
        root=root/'browser'/jid
        if read(root/'done.json')['key']!=key:
            raise ValueError('wrong job')
    path=folder(root,PRESETS[key])
    idx=read(path/'index.json')
    if idx['case']!=PRESETS[key] or idx['protocol']!=digest(root/'protocol.json'):
        raise ValueError('invalid protocol')
    return path,idx


@lru_cache(maxsize=5)
def recording(root,key,jid):
    path,idx=locate(root,key,jid)
    folder_path=path/idx['folder']
    if digest(folder_path/'physics.npz')!=idx['physics']:
        raise ValueError('record mismatch')
    record=bundle(folder_path,diagnostic=True)
    record.update(index=idx,events=read(path/'events.json'),job=jid,
                  faces=build(rail=5.5,n=idx['case']['n']).flex_elem.reshape(-1,3).tolist())
    return compress(record)


def compress(obj):
    return gzip.compress(json.dumps(obj,separators=(',',':'),allow_nan=False).encode(),compresslevel=1)


@lru_cache(maxsize=1)
def assets():
    data=geometry(build(rail=5.5))
    data['assets']=json.loads(gzip.decompress(arm_scene()))
    data['assets'].append([[20],right_tool()])
    return compress(data)


def renderer():
    src=(V/'viewer.js').read_text(encoding='utf8')
    view=src[:src.index('function pause()')]
    view=view.replace('triangles(f.xyz,data.cloth)','triangles(f.xyz,mode.faces)')
    view=view.replace('for(let i=0;i<49;i++)for(const j of [i%7<6?i+1:-1,i+7])',
        'const side=r.mesh;for(let i=0;i<side*side;i++)for(const j of [i%side<side-1?i+1:-1,i+side])')
    view=view.replace('j<49','j<side*side')
    if 'const side=r.mesh' not in view or 'mode.faces' not in view:
        raise ValueError('Renderer interface changed')
    view=view.replace('for(const [i,jaw]', """
 const ring=[];
 for(let i=0;i<96;i++)for(const k of [i,i+1]){
  const angle=k*Math.PI/48;
  ring.push(21+5*Math.cos(angle),-32+5*Math.sin(angle),-18.30,0,0,1)
 }
 objects.push(mesh(new Float32Array(ring),[1,.73,.24],-1,gl.LINES));
 for(const [i,jaw]""")
    return view+src[src.index('let prev;'):src.index('try{\n data=')]


def status(root,jid,cmd):
    with LOCK:
        if jid not in active:
            raise ValueError('未知任务')
        p=active[jid]
        job=root/'browser'/jid
        if cmd=='reset' and p.poll() is None:
            p.terminate()
            p.wait(timeout=10)
            return dict(state='stopped')
        if cmd=='pause':
            (job/'pause').touch()
        elif cmd=='step' and (job/'pause').exists():
            (job/'step').touch()
        elif cmd=='resume':
            for flag in ('step','pause'):
                (job/flag).unlink(missing_ok=True)
        if (job/'done.json').exists():
            return dict(state='done',**read(job/'done.json'))
        if p.poll() is not None:
            return dict(state='failed')
        f=job/'progress.json'
        tick=read(f) if f.exists() else dict(tick=0,paused=False)
        return dict(state='running',**tick)


class Handler(BaseHTTPRequestHandler):
    presets=PRESETS
    script=HERE/'lab24.py'
    html=HERE/'timing.html'
    js=HERE/'timing.js'
    load_record=staticmethod(recording)

    def cases(self,root):
        return list(self.presets.values())

    def log_message(self,*args):
        pass

    def send(self,body,mime='application/json',zipped=False):
        if not isinstance(body,bytes):
            body=json.dumps(body,ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header('Content-Type',mime+'; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        if zipped:
            self.send_header('Content-Encoding','gzip')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def valid(self):
        host=f'127.0.0.1:{self.server.server_port}'
        return self.headers.get('Host')==host and self.headers.get('Origin','http://'+host)=='http://'+host

    def do_GET(self):
        if not self.valid():
            return self.send_error(403)
        root=self.server.root
        path=urlsplit(self.path).path
        try:
            if path=='/':
                return self.send(self.html.read_bytes(),'text/html')
            if path=='/app.js':
                return self.send((renderer()+self.js.read_text(encoding='utf8')).encode(),'application/javascript')
            if path=='/assets':
                return self.send(assets(),zipped=True)
            if path=='/cases':
                return self.send(self.cases(root))
            if path.startswith('/data/'):
                _,_,key,jid=path.split('/')
                return self.send(self.load_record(root,key,jid),zipped=True)
            if path.startswith('/status/'):
                return self.send(status(root,path.split('/')[-1],'poll'))
        except (KeyError,ValueError,FileNotFoundError):
            return self.send_error(404)
        self.send_error(404)

    def do_POST(self):
        if not self.valid() or self.headers.get('X-Lab')!='24':
            return self.send_error(403)
        try:
            size=int(self.headers['Content-Length'])
            if not 0<size<512:
                raise ValueError('payload')
            data=json.loads(self.rfile.read(size))
            if self.path=='/run':
                return self.send(dict(id=launch(self.server.root,data['key'],data.get('paused',False),
                                                presets=self.presets,worker_path=self.script)))
            if self.path in ('/pause','/resume','/step','/reset'):
                return self.send(status(self.server.root,data['id'],self.path[1:]))
        except (KeyError,ValueError,TypeError) as e:
            return self.send(dict(error=str(e)))
        self.send_error(404)


def serve(root,port,handler=Handler,check_config=config):
    check_config(root)
    renderer()
    with ThreadingHTTPServer(('127.0.0.1',port),handler) as server:
        server.root=root
        url=f'http://127.0.0.1:{server.server_port}/'
        (root/'lab_url.txt').write_text(url)
        print(url,flush=True)
        try:
            server.serve_forever()
        finally:
            for p in active.values():
                if p.poll() is None:
                    p.terminate()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--port',type=int,default=0)
    ap.add_argument('--job',nargs=2)
    args=ap.parse_args()
    root=args.root.resolve()
    if args.job:
        jid,key=args.job
        if not re.fullmatch('[0-9a-f]{16}',jid):
            raise ValueError('job')
        worker(root,root/'browser'/jid,PRESETS[key])
    else:
        serve(root,args.port)
