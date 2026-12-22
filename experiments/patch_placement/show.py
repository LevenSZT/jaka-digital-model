"""Standalone WebGL playback using the audited URDF and CAD scene from stage 15."""
import sys
import json
import re
from pathlib import Path
import placement
from render import render


def publish(root, names):
    paths={f'run{i}':root/name for i,name in enumerate(names)}
    options=[]
    for k,p in paths.items():
        r=json.loads((p/'result.json').read_text())
        if (r['target_mm'] != [21,-32] or not r['passed']
                or r['within_5mm'] != (r['final_offset_mm'] <= 5)):
            raise ValueError('Only verified physical trials are supported.')
        label=(f"{r['arm']} · {round(r['dt']*1e6)} µs · μ {r['mu']} · "
               f"X {r['pickup_shift_mm']:+.1f} · {r['profile']}")
        options.append(f'<option value="{k}">{label}</option>')
    dest=root/'replay.html'
    render(dest,paths)
    html=dest.read_text(encoding='utf8')
    html=re.sub('<option .*?</select>',''.join(options)+'</select>',html,count=1)
    html=html.replace('从 RCM 起始姿态到柔性片释放','定点放置 · 柔性片中心误差')
    html=html.replace('起点取自 C7 / R7 规划快照。','台架目标 (21, −32) mm。圆圈半径 5 mm，按静置后薄片中心判定。')
    html=html.replace('function draw(){',"""
function trace(f){
 const c=document.getElementById('trace'),g=c.getContext('2d');
 g.clearRect(0,0,360,360);
 g.fillStyle='#0c2739eb';g.fillRect(0,0,360,360);
 g.lineWidth=2;g.strokeStyle='#7b95a4';
 const point=v=>[180+(v.row[3]-21)*9,200-(v.row[4]+32)*9];
 g.beginPath();g.moveTo(16,200);g.lineTo(344,200);g.moveTo(180,60);g.lineTo(180,340);g.stroke();
 g.strokeStyle='#ffb55a';g.lineWidth=4;g.beginPath();g.arc(180,200,45,0,2*Math.PI);g.stroke();
 g.strokeStyle='#63e6cc';g.beginPath();
 for(const v of mode.frames){
   if(v.t>f.t)break;
   g.lineTo(...point(v))
 }
 g.stroke();
 const [x,y]=point(f);
 if(y>50&&y<350&&x>0&&x<360){
   g.fillStyle='#63e6cc';g.beginPath();g.arc(x,y,8,0,2*Math.PI);g.fill()
 }
 g.fillStyle='#0c2739';g.fillRect(0,0,360,50);g.fillStyle='white';
 g.font='25px Microsoft YaHei, sans-serif';
 g.fillText('XY 偏差   '+Math.hypot(f.row[3]-21,f.row[4]+32).toFixed(2)+' mm',18,34);
}
function draw(){""")
    html=html.replace('const w=canvas.clientWidth','trace(f);const w=canvas.clientWidth')
    html=html.replace('<div id="tip">','<canvas id="trace" width="360" height="360" aria-label="平面误差轨迹"></canvas><div id="tip">')
    html=html.replace('</style>','#trace{position:absolute;bottom:46px;right:12px;width:min(170px,23%);height:auto;pointer-events:none;border-radius:8px}@media(max-width:620px){#trace{display:none}}</style>')
    html=html.replace("r.passed?'通过夹持与释放检查 · 落点另计'", "r.passed?(r.within_5mm?'通过夹取与放置 · 误差 ≤ 5 mm':'夹取通过 · 落点超出 5 mm')")
    html=html.replace("className=r.passed?'':'fail'","className=r.passed&&r.within_5mm?'':'fail'")
    if not all(token in html for token in ('trace(f);const w','<canvas id="trace"', '夹取通过 · 落点超出 5 mm')):
        raise ValueError('Viewer template changed')
    dest.write_text(html,encoding='utf8')

if __name__=='__main__':
    publish(Path(sys.argv[1]),sys.argv[2:])
