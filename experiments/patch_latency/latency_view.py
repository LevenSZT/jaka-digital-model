"""Offline WebGL replay and matched sensor-delay comparisons."""
from latency import PAIRS, POLICIES
from experiments.patch_grip.replay import publish as viewer
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

INK, ORANGE, GREEN, RED = '#16364a', '#ba6126', '#007565', '#b33841'
REPLAY = (1, 0, 3, 10, 7)


def replay(root):
    selection = []
    for i in REPLAY:
        pair = PAIRS[i]
        for mode in POLICIES:
            label = '直接使用' if mode=='stale' else '时刻对齐'
            detail = f'噪声 {pair.seed}' if pair.seed else f'{pair.spec[1]} μs'
            selection.append((pair.name(mode), f'{pair.lag} ms · {label} · {detail}'))
    viewer(root, selection)
    path = root/'replay.html'
    doc = path.read_text(encoding='utf8')
    doc = doc.replace('下放失持与延迟补偿', '传感延迟与下放时刻对照')
    doc = doc.replace('点击「下放」检查开钳前的双瓣接触。切换到第 5、6 项比较相同延迟与噪声下的落点。',
                      '每两项共用一组参数。点击「下放」或「静置」后切换策略。观测、修正时刻均相对下放起点。')
    if 'r.command_mm.map' not in doc or '开钳 XY 参数' not in doc:
        raise ValueError('Previous replay template changed')
    doc = doc.replace('开钳 XY 参数', '下放修正 X / Y')
    doc = doc.replace('r.command_mm.map', '[r.lower_x_mm,r.lower_y_mm].map')
    doc = doc.replace('全程双瓣接触', '下放保持双瓣')
    doc = doc.replace('<div class="row">下放首次失持',
                      '<div class="row">观测末端 / 开始修正<strong id="timing"></strong></div>'
                      '<div class="row">落点 ΔX / ΔY<strong id="signed"></strong></div>'
                      '<div class="row">下放首次失持')
    doc = doc.replace("$('condition').textContent=", """
 $('signed').textContent=r.target_mm.map((t,i)=>(r.end_mm[i]-t).toFixed(2)).join(', ')+' mm';
 $('timing').textContent=r.lower_sensor.observation_end_ms+' / '+r.lower_sensor.wait_ms+' ms';
 $('condition').textContent=""")
    if 'function choose(){' not in doc or '<footer>' not in doc:
        raise ValueError('Viewer template changed')
    doc = doc.replace('<footer>', """<footer>
    <div class="row" style="flex-wrap:wrap;gap:10px;padding:9px 0">
    <button id="compare">切换配对策略</button>
    <button id="atStart">下放起点</button><button id="atApply">对齐修正时刻</button>
    <strong id="delta"></strong><span id="frameGap"></span></div>""")
    doc = doc.replace("function choose(){", """
    function matched(){
      const start=Number($('mode').value) & ~1;
      return [data.cases[start],data.cases[start+1]];
    }
    $('compare').onclick=()=>{
      $('mode').value=String(Number($('mode').value)^1);
      choose();
    };
    function seekCorrection(offset){
      pause();
      const first=mode.frames.findIndex(f=>f.phase==='lower');
      show(first-1+offset/5);
    }
    $('atStart').onclick=()=>seekCorrection(0);
    $('atApply').onclick=()=>seekCorrection(matched()[1].result.lower_sensor.wait_ms);
    function choose(){
      const [before,after]=matched().map(c=>c.result.final_offset_mm);
      $('delta').textContent='末态误差　直接 '+mm(before)+'　对齐 '+mm(after);
      $('compare').textContent=Number($('mode').value)%2?'切换到直接使用':'切换到时刻对齐';
    """)
    doc = doc.replace("$('clock').textContent=", """
      const xy=matched().map(c=>c.frames[Number($('slider').value)].row.slice(3,5));
      $('frameGap').textContent='当前中心间距 '+mm(Math.hypot(xy[0][0]-xy[1][0],xy[0][1]-xy[1][1]));
      $('clock').textContent=""")
    path.write_text(doc, encoding='utf8')


def plot(root, pairs):
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],
                         'font.size':11, 'axes.unicode_minus':False})
    focus = [r for r in pairs if r['case']==1 and not r['seed']]
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    fig.subplots_adjust(left=.08, right=.96, top=.69, bottom=.225)
    fig.text(.05,.89,'传感延迟如何影响落点？', fontsize=20, color=INK, weight='bold')
    fig.text(.05,.81,'C7 左钳    ·    9×9 网格    ·    100 μs 时间步    ·    摩擦参数 0.80    ·    起点 +1.1 mm', color=INK)
    x = np.arange(len(focus))
    for offset,key,color,name in [(-.19,'stale_mm',ORANGE,'直接用旧观测'),(.19,'aligned_mm',GREEN,'等到指定观测再修正')]:
        bars = ax.bar(x+offset, [r[key] for r in focus], .355, color=color, label=name)
        ax.bar_label(bars, fmt='%.2f', padding=-21, color='white', weight='bold')
    ax.axhline(5, color=RED, ls='--', label='5 mm 目标', zorder=0)
    ax.set_xticks(x,[f"{r['lag_ms']} ms" for r in focus])
    ax.set_ylabel('最终平面误差 (mm)')
    ax.set_ylim(0,max(6.2,ax.get_ylim()[1]+.25))
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,frameon=False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=INK, pad=7)
    fig.text(.05,.106,f"无延迟参照 {focus[0]['nominal_mm']:.3f} mm。两组下放时长都为 180 ms。", color=INK)
    fig.text(.05,.05,'规划周期 5 ms，18 和 20 ms 两档的对齐策略都在第 20 ms 开始修正。',color=INK,fontsize=10)
    fig.savefig(root/'delay.png',dpi=145)
    plt.close(fig)
    others = [r for r in pairs if r not in focus]
    fig, ax = plt.subplots(figsize=(11,6.6))
    fig.subplots_adjust(left=.27, right=.945, top=.77, bottom=.18)
    fig.text(.045,.90,'10 ms 延迟    /    换起点、时间步与噪声后再比较',fontsize=18,weight='bold',color=INK)
    fig.text(.045,.824,'各行只改变左侧标注的条件。其余沿用 +1.1 mm、100 μs、μ = 0.80 的设置。',color=INK)
    labels = {3:'起点 +0.9 mm',4:'起点 +1.3 mm',5:'时间步 50 μs',9:'摩擦参数 0.85',10:'摩擦参数 0.90'}
    y = np.arange(len(others))
    for offset,key,color,name in [(-.16,'stale_mm',ORANGE,'直接用旧观测'),(.16,'aligned_mm',GREEN,'等到指定观测再修正')]:
        bars = ax.barh(y+offset,[r[key] for r in others],.28,color=color,label=name)
        ax.bar_label(bars, fmt='%.2f',padding=5,color=INK,fontsize=9)
    ax.set_yticks(y,[f"噪声种子 {r['seed']}" if r['seed'] else labels[r['case']] for r in others])
    ax.invert_yaxis()
    ax.axvline(5,color=RED,ls='--',label='5 mm 目标',zorder=0)
    ax.set_xlim(0,max(6,ax.get_xlim()[1]+.6))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,colors=INK,pad=7)
    ax.legend(loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,-.08))
    fig.text(.04,.066,'平面误差 (mm)',color=INK)
    fig.savefig(root/'variants.png',dpi=145)
    plt.close(fig)


def publish(root, previous, pairs):
    plot(root, pairs)
    replay(root)
