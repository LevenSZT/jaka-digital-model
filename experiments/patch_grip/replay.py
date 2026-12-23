"""Offline WebGL diagnostics with the actual per-trial flex triangulation."""
from pathlib import Path
import sys
import json
import gzip
import re
import html
from grip import p
from render import bundle,geometry,build,arm_scene,right_tool,V

BASE='C7_100_0.85_+1.1_'
PAIR='C7_100_0.85_+1.3_n7_0.410_180_'
SELECTION=[
    (BASE+'n7_0.410_180_fixed','7×7 · 基准'),
    (BASE+'n9_0.410_180_fixed','9×9 · 基准'),
    (BASE+'n11_0.410_180_fixed','11×11 · 基准'),
    (BASE+'n9_0.426_180_fixed','9×9 · 闭合 0.426 rad'),
    (PAIR+'old-d10-s2002','7×7 · 延迟与噪声 · 旧策略'),
    (PAIR+'blend-d10-s2002','7×7 · 延迟与噪声 · 平滑策略'),
    (BASE+'n9_0.418_180_fixed_z+8','9×9 · 提高下放终点 · 0.418 rad'),
    (BASE+'n9_0.418_180_fixed_z+8_move+4_+4','9×9 · 搬运预补偿 (+4, +4) mm'),
]


def publish(root,selection=SELECTION):
    data=geometry(build(rail=5.5))
    data['assets']=json.loads(gzip.decompress(arm_scene()))
    data['assets'].append([[20],right_tool()])
    cases={}
    options=[]
    for i,(folder,title) in enumerate(selection):
        entry=bundle(root/folder,diagnostic=True)
        r=entry['result']
        n=r['mesh']
        if not all(len(f['xyz'])==n*n for f in entry['frames']):
            raise ValueError('Wrong mesh')
        entry['faces']=build(rail=5.5,n=n).flex_elem.reshape(-1,3).tolist()
        entry['loss']=r['phase']['lower']['first_loss_ms']
        if not r['passed']:
            label='物理检查未通过'
            if not r['checks']['held_until_open']:
                label='开钳前已失持'
            if not r['checks']['overlap']:
                label+=' · 重叠超限'
        elif not r['within_5mm']:
            label='夹持通过 · 落点超差'
        else:
            label='夹持与落点通过'
        entry['label']=label
        cases[str(i)]=entry
        options.append(f'<option value="{i}">{html.escape(title)}</option>')
    data['cases']=cases
    js=(V/'viewer.js').read_text(encoding='utf8')
    js=js.replace('triangles(f.xyz,data.cloth)','triangles(f.xyz,mode.faces)')
    js=js.replace('for(let i=0;i<49;i++)for(const j of [i%7<6?i+1:-1,i+7])',
                  'const side=r.mesh;for(let i=0;i<side*side;i++)for(const j of [i%side<side-1?i+1:-1,i+side])')
    js=js.replace('j<49','j<side*side')
    js=js.replace("$('badge').className=r.passed?", "$('badge').className=r.passed&&r.within_5mm?")
    js=re.sub(r"\$\('badge'\)\.textContent=.*?;", """
 $('badge').textContent=mode.label;
 $('loss').textContent=mode.loss==null?'全程双瓣接触':mode.loss.toFixed(2)+' ms';
 $('condition').textContent='C7 · 起点 X +'+r.pickup_shift_mm+' mm · μ '+r.mu;
 $('correction').textContent=r.command_mm.map(v=>v.toFixed(2)).join(', ')+' mm';""",js,count=1)
    js=js.replace("$('touch').textContent=", """
 $('slip').textContent=f.row[13].toFixed(2)+' mm/s';
 $('touch').textContent=""")
    if 'const side=r.mesh' not in js or 'mode.label' not in js:
        raise ValueError('Viewer template changed')
    doc=(V/'viewer.html').read_text(encoding='utf8')
    doc=doc.replace('</style>', '@media(min-width:801px){section{height:auto;min-height:460px}canvas{position:absolute;inset:0}}</style>')
    doc=re.sub('<option .*?</select>',''.join(options)+'</select>',doc,count=1)
    doc=doc.replace('从 RCM 起始姿态到柔性片释放','下放失持与延迟补偿')
    doc=re.sub('<p>左臂.*?</p>', '<p>点击「下放」检查开钳前的双瓣接触。切换到第 5、6 项比较相同延迟与噪声下的落点。</p>',doc,count=1)
    doc=doc.replace('<b>整轮统计</b>',"""
    <div class="row">当前切向速率<strong id="slip"></strong></div>
    <b id="condition"></b>
    <div class="row">下放首次失持<strong id="loss"></strong></div>
    <div class="row">开钳 XY 参数<strong id="correction"></strong></div>""")
    js=js.replace('/*DATA*/',json.dumps(data,allow_nan=False,separators=(',',':')))
    (root/'replay.html').write_text(doc.replace('/*SCRIPT*/',js),encoding='utf8')


if __name__=='__main__':
    publish(Path(sys.argv[1]))
