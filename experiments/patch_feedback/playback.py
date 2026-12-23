"""Add the feedback observation and chosen action to the offline CAD replay."""
import sys
from pathlib import Path
from feedback import p
from show import publish


def playback(root,names):
    publish(root,names)
    file=root/'replay.html'
    html=file.read_text(encoding='utf8')
    html=html.replace('定点放置 · 柔性片中心误差','柔性片放置 · 开钳前反馈')
    html=html.replace('<b>整轮统计</b>',
        '<b>开钳前 20 ms · 仿真测量</b><div id="decision"></div><hr><b>整轮统计</b>')
    html=html.replace("trace(f);const w", """
 const sensor=r.sensor;
 const action=r.command_mm.map(v=>v.toFixed(2)).join(', ');
 const selected=({fixed:'固定',sense:'反馈',hybrid:'混合'})[r.profile];
 const before=mode.frames.find(v=>v.phase==='release').t;
 const ready=f.t>=before;
 $('decision').textContent=ready?
    selected+' · 修正 ('+action+') mm  ｜  法向力之和 '+(sensor.normal_N[0]+sensor.normal_N[1]).toFixed(3)+' N  ｜  切向速率 '+sensor.slip_mm_s.toFixed(2)+' mm/s':
    '等待下放结束';
 trace(f);const w""")
    if 'id="decision"' not in html or 'const sensor=r.sensor' not in html:
        raise ValueError('Replay template has changed')
    file.write_text(html,encoding='utf8')


if __name__=='__main__':
    playback(Path(sys.argv[1]),sys.argv[2:])
