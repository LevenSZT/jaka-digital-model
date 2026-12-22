"""Package four audited trials with the stage 15 CAD renderer."""
from study import Path,sys
from render import render
import re

if __name__=='__main__':
    root=Path(sys.argv[1])
    cases={
        'C7':root/'C7_25_0.65_0.418_short','R7':root/'R7_25_0.65_0.418_short',
        'c20':root/'C7_100_0.85_0.410_old','r20':root/'R7_100_0.85_0.410_old'
    }
    labels=['C7 · 25 µs / μ 0.65 / 原位开钳','R7 · 25 µs / μ 0.65 / 原位开钳',
            'C7 · 100 µs / μ 0.85 / 回升开钳','R7 · 100 µs / μ 0.85 / 回升开钳']
    html=root/'replay.html'
    render(html,cases)
    options=''.join(f'<option value="{key}">{name}</option>' for key,name in zip(cases,labels))
    text=re.sub(r'<option .*?</select>',options+'</select>',html.read_text(encoding='utf8'),count=1)
    text=text.replace('从 RCM 起始姿态到柔性片释放','柔性片释放 · 整臂轨迹复核').replace(
        '切换配置比较落点','两组均下放 180 ms，标称组闭合 0.418 rad，高摩擦组 0.410 rad')
    html.write_text(text,encoding='utf8')

