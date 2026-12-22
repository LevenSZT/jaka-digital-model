"""Start outside the project directory and verify the desktop and all mesh URLs."""
from pathlib import Path
import json,re,subprocess,sys,tempfile,time
from urllib.request import urlopen
root=Path(__file__).resolve().parents[1]
with tempfile.TemporaryFile(mode='w+t',encoding='utf-8') as log:
    process=subprocess.Popen([sys.executable,str(root/'scripts/desktop_twin.py'),'--port','0'],cwd=tempfile.gettempdir(),stdout=log,stderr=log)
    try:
        base=None
        for _ in range(100):
            log.seek(0);text=log.read()
            match=re.search(r'Desktop twin: (http://127\.0\.0\.1:\d+/)',text)
            if match:base=match[1];break
            if process.poll() is not None:raise RuntimeError(text)
            time.sleep(.1)
        if base is None:raise RuntimeError('Server startup timed out')
        with urlopen(base,timeout=10) as response:
            html=response.read().decode('utf-8');assert 'scopeView' in html and 'wgrip' in html
        with urlopen(base+'sim_state',timeout=10) as response:state=json.load(response)
        assert {a['name'] for a in state['arms']}=={'left','right','assistant'}
        urls={m['visual_mesh'] for a in state['arms'] for m in a['meshes'] if m['visual_mesh']}
        for url in sorted(urls):
            with urlopen(base.rstrip('/')+url,timeout=10) as response:
                assert response.status==200 and len(response.read())>84,url
        scope=next(a for a in state['arms'] if a['name']=='assistant')['endoscope']
        assert all(k in scope for k in ['camera_center','camera_forward','camera_up'])
        print(json.dumps({'desktop_http':'passed','model_urls_checked':len(urls),'outside_project_cwd':True},indent=2))
    finally:
        process.terminate()
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:process.kill();process.wait()
