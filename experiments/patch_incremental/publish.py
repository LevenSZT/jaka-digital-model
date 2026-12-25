"""Verify the complete C7 comparison and publish an offline paired WebGL replay."""
from pathlib import Path
import argparse
import json
import numpy as np
from physical import CASES, MATCHED, archived, arrays, decision, verify_prefix, reference, feedback, window
from protocol import matrix, read, digest, dump, inspect, write_csv, ROOT, rows
from experiments.patch_grip.replay import publish as viewer
from experiments.patch_timing.review import extremes
from incremental import LocalPlan, HERE


def check_all(out,prev):
    hashes=read(prev/'manifest.json')
    for name,sha in hashes.items():
        if digest(prev/name)!=sha:
            raise ValueError('Archive has changed: '+name)
    cases=matrix()
    result=[]
    models={}
    for key,(name,cost) in CASES.items():
        c=cases[name]
        parent=out/'physical'/key
        record=read(parent/'index.json')
        trial=parent/record['folder']
        ref=archived(prev,c)
        old=inspect(ref)[0]
        e=decision(c,cost)
        if (record['event']!=e or record['physics_sha']!=digest(trial/'physics.npz') or
                record['original_sha']!=digest(ref/'physics.npz')):
            raise ValueError('Record mismatch')
        f=archived(prev,reference(c))
        a,q,ctrl,h=arr=arrays(trial)
        base=arrays(f)
        rec,_=inspect(trial)
        r=read(trial/'result.json')
        us=c['us']
        cut=r['phase_start']['lower']
        wait=(e['apply'] or 0)//1000
        if record['fallback']:
            verify_prefix(base,arr,len(a),5000//us)
            wait=0
            xy=(0.,0.)
        else:
            hist=window(a[:cut+e['decision']//us],cut,us,e)
            xy,signal=feedback(hist,c,e)
            if signal!=r['lower_sensor'] or e['arrival']>e['decision'] or e['apply']>20000:
                raise ValueError('Causality check failed')
            verify_prefix(base,arr,cut+wait*1000//us,5000//us)
            if c['shift'] not in models:
                models[c['shift']]=LocalPlan(c['shift'])
            model=models[c['shift']]
            model.prepare(out/'models',wait)
            np.testing.assert_array_equal(model.solve(xy,wait)[0],q)
        np.testing.assert_array_equal(ctrl,base[2])
        np.testing.assert_array_equal(h,base[3])
        if (list(xy)!=record['command_mm'] or rec['qualified']!=record['passed'] or
                old['qualified']!=record['old_pass'] or not rec['geometry']):
            raise ValueError(key)
        extra=extremes(q,h,r,xy,wait//5)
        if extra['tcp_error_mm']>.001:
            raise ValueError('TCP mismatch')
        item={k:v for k,v in record.items() if k not in
              ('folder','event','wall','command_mm','xy_mm','physics_sha','original_sha')}
        item.update(x_mm=a[-1,3],y_mm=a[-1,4],apply_us=e['apply'] if not record['fallback'] else None,
                    wall_ms=record['wall'].get('feedback_and_plan_ms'),**extra)
        result.append(item)
    write_csv(out/'physical.csv',result)
    matched=[r for r in result if r['matched']]
    summary=dict(matched=len(matched),baseline_pass=sum(r['old_pass'] for r in matched),
        local_pass=sum(r['passed'] for r in matched),
        changed_verdict=[r['id'] for r in matched if r['passed']!=r['old_pass']],
        max_shift_mm=max(r['delta_mm'] for r in matched),max_tcp_mm=max(r['tcp_error_mm'] for r in result),
        samples=sum(r['samples'] for r in result),steps=sum(r['steps'] for r in result),
        geometry=sum(r['geometry'] for r in result),min_gap_mm=min(r['gap_mm'] for r in result),
        min_ratio=min(r['ratio'] for r in result),max_rcm_mm=max(r['axis_mm'] for r in result),
        archived_files=len(hashes),source={p.relative_to(ROOT).as_posix():digest(p)
                for p in [*HERE.glob('*.py'),HERE.parent/'patch_grip'/'grip.py']})
    dump(out/'summary.json',summary)
    return result


def chart(out, records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11})
    fig,ax=plt.subplots(figsize=(11.4,6.5))
    fig.subplots_adjust(left=.085,right=.97,bottom=.21,top=.72)
    fig.text(.05,.91,'同一修正时刻下，两种规划方法的落点误差',fontsize=19,color='#143647',weight='bold')
    fig.text(.05,.84,'C7 左钳   /   100 μs 物理步   /   8 对完整仿真   /   误差越小越好',color='#455e73')
    selected=[r for r in records if r['matched']]
    x=np.arange(len(selected))
    for off,col,k,label in [(-.19,'#526989','old_mm','完整重算'),(.19,'#047e74','error_mm','局部近似')]:
        bars=ax.bar(x+off,[r[k] for r in selected],.36,color=col,label=label)
        ax.bar_label(bars,fmt='%.2f',fontsize=9,padding=4)
    ax.axhline(5,color='#bc4939',linestyle='--',label='落点阈值')
    ax.set_ylim(0,6.8)
    ax.set_ylabel('平面误差 (mm)')
    ax.set_xticks(x,['10 ms','5 ms','20 ms','抖动 2402','11 × 11','新起点 1','新起点 3','抖动 2401'])
    ax.legend(loc='lower left',bbox_to_anchor=(0,1),ncol=3,frameon=False)
    ax.tick_params(length=0,pad=7)
    ax.spines[:].set_visible(False)
    fig.text(.05,.068,'落点达标仍须核对夹持与静置。抖动 2402 的两次落点都在圈内，但静置检查均未通过。',color='#455e73')
    fig.savefig(out/'comparison.png',dpi=140)
    plt.close(fig)


def divergence(out,prev):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,5.6))
    traces=[]
    for key in MATCHED:
        record=read(out/'physical'/key/'index.json')
        path=out/'physical'/key/record['folder']
        a=arrays(archived(prev,matrix()[key]))[0]
        b=arrays(path)[0]
        r=read(path/'result.json')
        s=r['phase_start']
        t=(np.arange(len(a))-s['lower'])*r['dt']*1000
        delta=np.linalg.norm(a[:,3:6]-b[:,3:6],axis=1)
        def first(mask):
            hit=np.flatnonzero(mask)
            return round(float(t[hit[0]]),5) if len(hit) else ''
        traces.append(dict(case=key,first_1um_ms=first(delta>=.001),first_10um_ms=first(delta>=.01),
            first_100um_ms=first(delta>=.1),first_1000um_ms=first(delta>=1),
            first_jaw_difference_ms=first(a[:,0]!=b[:,0]),first_plate_difference_ms=first(a[:,7]!=b[:,7]),
            pre_open_mm=delta[s['release']-1],pre_withdraw_mm=delta[s['withdraw']-1],
            peak_mm=delta.max(),end_mm=delta[-1]))
        if key in ('fast_B','center_B','slow_B'):
            mask=(t>=0)&(t<=650)
            label,color={'fast_B':('5 ms','#516994'),'center_B':('10 ms','#00766a'),
                         'slow_B':('20 ms','#b24330')}[key]
            ax.plot(t[mask],delta[mask],color=color,label=label,lw=2)
    write_csv(out/'divergence.csv',traces)
    ax.axvspan(180,265,color='#dae5ec',alpha=.6)
    ax.text(222.5,2.65,'开钳',ha='center')
    ax.set(xlabel='下放开始后的仿真时间 (ms)',ylabel='两条轨迹的薄片中心间距 (mm)',xlim=(0,650),ylim=(-.05,3.15))
    ax.set_title('完整规划与局部近似的差异从何时开始放大？',loc='left',pad=20,weight='bold',size=16)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(frameon=False,loc='upper left',title='观测延迟')
    fig.tight_layout(pad=2)
    fig.savefig(out/'divergence.png',dpi=145)
    plt.close(fig)


def replay(out,prev):
    selection=[]
    for key,label in [('center_B','10 ms'),('slow_B','20 ms'),('g11u100_B','11×11'),
                      ('jitter2402_B','静置复核'),('budget_center_B','预留计算时间')]:
        item=read(out/'physical'/key/'index.json')
        selection.append((archived(prev,matrix()[item['source']]),label+' / 原完整规划'))
        selection.append((out/'physical'/key/item['folder'],label+' / 局部近似'))
    paired_view(out,selection)


def paired_view(out,selection,*,title='C7 · 规划方法与落点对照',
                guide='前四对使用相同修正时刻。最后一对比较 10 ms 与预留一个计算周期后的 15 ms。',
                legend=('完整','局部'),toggle='同帧切换规划方法'):
    """Render paired C7 recordings with a common target. Labels are plain text."""
    from html import escape
    if not selection or len(selection)%2:
        raise ValueError('Expected pairs of recordings')
    display=[]
    for path,_ in selection:
        r=read(path/'result.json')
        display.append(dict(error_mm=r['final_offset_mm'],passed=r['passed'] and r['within_5mm']))
    dump(out/'display.json',display)
    viewer(out,selection)
    file=out/'replay.html'
    text=file.read_text(encoding='utf8')
    text=text.replace('下放失持与延迟补偿',escape(title))
    text=text.replace('点击「下放」检查开钳前的双瓣接触。切换到第 5、6 项比较相同延迟与噪声下的落点。',
            escape(guide))
    text=text.replace('<b id="condition">','<button id="toggle">同帧切换规划方法</button><b id="condition">')
    text=text.replace('全程双瓣接触','下放保持双瓣').replace('开钳 XY 参数','下放修正量')
    text=text.replace('r.command_mm.map','[r.lower_x_mm,r.lower_y_mm].map')
    text=text.replace("$('mode').onchange=choose;", """$('mode').onchange=choose;
 $('toggle').onclick=()=>{$('mode').value=String(Number($('mode').value)^1);choose()};""")
    # The flexible sheet can cover the target. Keep the two final XY points visible.
    text=text.replace('</style>', """#toggle{display:block;margin:10px 0;width:100%}
    #map{position:absolute;right:12px;bottom:12px;background:#102a3de8;padding:9px;
    border-radius:10px;font-size:12px;text-align:center;pointer-events:none}
    #map svg{display:block;width:128px;margin:auto}
    @media(max-width:800px){#map{bottom:64px}#map svg{width:85px}}</style>""")
    text=text.replace('</section>',"""<div id="map">最终落点 XY · 半径 5 mm
    <svg viewBox="-80 -80 160 160" aria-label="最终偏差对比，右方为正 X，上方为正 Y">
    <circle r="50" stroke="#96b5c8" fill="#18394d" stroke-dasharray="4 3"/>
    <path d="M-65 0H65 M0 -65V65" stroke="#607c92"/>
    <path d="M-6 0H6 M0 -6V6" stroke="#ffae54" stroke-width="2"/>
    <circle id="refPoint" r="7" stroke="#88c5ff" stroke-width="3" fill="none"/>
    <circle id="newPoint" r="4" fill="#49ebbd"/></svg>
    <span style="color:#88c5ff">○ 完整</span>　<span style="color:#49ebbd">● 局部</span>
    </div></section>""")
    text=text.replace("const atEnd=mode", """const first=Number($('mode').value)&~1;
 for(const [i,id] of ['refPoint','newPoint'].entries()){
   const [x,y]=data.cases[first+i].result.end_mm;
   $(id).setAttribute('cx',(x-21)*10);
   $(id).setAttribute('cy',-(y+32)*10);
 }
 const atEnd=mode""")
    text=text.replace('○ 完整','○ '+escape(legend[0])).replace('● 局部','● '+escape(legend[1]))
    text=text.replace('同帧切换规划方法',escape(toggle))
    if "$('toggle').onclick" not in text or 'id="newPoint"' not in text:
        raise ValueError('Viewer contract changed')
    file.write_text(text,encoding='utf8')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    ap.add_argument('previous',type=Path)
    args=ap.parse_args()
    out,prev=args.out.resolve(),args.previous.resolve()
    records=check_all(out,prev)
    chart(out,records)
    divergence(out,prev)
    replay(out,prev)
