"""Show the causal detector state at each recorded 5 ms frame."""
import json
from pathlib import Path
import sys
import numpy as np
from release import p
from stability import RestMonitor
from show import publish

SELECTION=['C7_100_0.85_+1.5_n7_y6.95','R7_100_0.85_+1.5_n7_y6.95',
           'C7_100_0.85_+1.1_n7_clean','C7_100_0.85_+1.1_n7_delay',
           'C7_100_0.85_+1.1_n7_noise','C7_100_0.85_+1.1_n7_both']


def playback(root):
    states={}
    for i,name in enumerate(SELECTION):
        folder=root/name
        r=json.loads((folder/'result.json').read_text())
        us=round(r['dt']*1e6)
        if r['mesh']!=7:
            raise ValueError('This viewer assumes a 7 by 7 patch')
        with np.load(folder/'trace.npz') as trace:
            a=trace['rows'][30000//us:][:r['steps']-r['release_index']]
        monitor=RestMonitor(us)
        n=monitor.count
        flags=[monitor.push(a[j:j+n],(j+n)*us//1000) for j in range(0,len(a),n)]
        states['run'+str(i)]=dict(flags=flags,cut=r['release_index']//n)
    publish(root,SELECTION)
    path=root/'replay.html'
    html=path.read_text(encoding='utf8')
    html=html.replace('定点放置 · 柔性片中心误差','柔性片释放 · 静置检测')
    html=html.replace('<b>整轮统计</b>',
        '<b>连续 100 ms 静置检测</b><div id="decision"></div><hr><b>整轮统计</b>')
    html=html.replace('function trace(f){','const stableMap='+json.dumps(states)+';function trace(f){')
    html=html.replace('trace(f);const w',"""
 const st=stableMap[$('mode').value],idx=Number($('slider').value)-st.cut;
 const tag=({clean:'原信号',delay:'延迟 10 ms',noise:'加入噪声',both:'延迟和噪声'})[r.profile]||'固定修正';
 const command=r.command_mm.map(x=>x.toFixed(2)).join(', ');
 $('decision').textContent=idx<0?'等待开钳':
   tag+' · 修正 ('+command+') mm · '+(st.flags[idx]?'已稳定':'未稳定');
 trace(f);const w""")
    if 'id="decision"' not in html or 'st.flags[idx]' not in html:
        raise ValueError('Playback template changed')
    path.write_text(html,encoding='utf8')


if __name__=='__main__':
    playback(Path(sys.argv[1]))
