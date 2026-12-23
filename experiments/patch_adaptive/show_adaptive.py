"""Self-contained replays and paired endpoint diagrams for the CAD bench."""
# Initialize the MuJoCo plugin DLLs before loading Matplotlib on Windows.
from adaptive import CASES, folder
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES = {'fixed':'原轨迹', 'feedback':'X 反馈', 'constant':'固定 −3 mm', 'vector':'XY 反馈'}
COLORS = {'fixed':'#b96320', 'feedback':'#185f9a', 'constant':'#817992', 'vector':'#007c69'}
INK = '#183348'
REPLAY = [(1, k) for k in ('fixed', 'constant', 'feedback', 'vector')] + [
    (i, k) for i in (3, 4) for k in ('fixed','vector')] + [(6, 'fixed'), (6, 'feedback')]


def replay(root):
    from experiments.patch_grip.replay import publish as viewer
    selection = []
    for i, law in REPLAY:
        spec = CASES[i]
        label = f'{NAMES[law]} · 起点 +{spec[3]} mm · {spec[1]} μs'
        selection.append((folder(spec, law), label))
    viewer(root, selection)
    file = root/'replay.html'
    doc = file.read_text(encoding='utf8')
    doc = doc.replace('下放失持与延迟补偿', '低摩擦放置 · 下放前反馈对照')
    doc = doc.replace('点击「下放」检查开钳前的双瓣接触。切换到第 5、6 项比较相同延迟与噪声下的落点。',
                      '前四项比较同一起点的四种动作。第 5–8 项是新起点对照，最后两项复核 25 μs 步长下的 X 反馈。')
    if 'r.command_mm.map' not in doc or '开钳 XY 参数' not in doc:
        raise ValueError('Previous template changed')
    doc = doc.replace('开钳 XY 参数', '下放修正 X / Y')
    doc = doc.replace('r.command_mm.map', '[r.lower_x_mm||0,r.lower_y_mm||0].map')
    doc = doc.replace('全程双瓣接触', '下放保持双瓣')
    doc = doc.replace('<div class="row">下放首次失持',
                      '<div class="row">落点 ΔX / ΔY<strong id="signed"></strong></div>'
                      '<div class="row">下放首次失持')
    doc = doc.replace("$('condition').textContent=", """
 $('signed').textContent=r.target_mm.map((t,i)=>(r.end_mm[i]-t).toFixed(2)).join(', ')+' mm';
 $('condition').textContent=""")
    file.write_text(doc, encoding='utf8')


def plot(root, pairs):
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],
                         'font.size':11, 'axes.unicode_minus':False})
    fig, ax = plt.subplots(figsize=(11.2, 6.25))
    fig.subplots_adjust(left=.11, right=.96, top=.70, bottom=.21)
    fig.text(.05, .90, '低摩擦放置    /    同一起点的四种动作', color=INK, fontsize=20, weight='bold')
    fig.text(.05, .825, 'C7 左钳    ·    9×9 网格    ·    时步 100 μs    ·    μ = 0.80    ·    平面误差 (mm)', color=INK)
    x = np.arange(5)
    rows = sorted([r for r in pairs if r['vector_mm']!='' and r['constant_mm']!=''], key=lambda r:r['shift'])
    for j, key in enumerate(('fixed', 'constant', 'feedback', 'vector')):
        vals = [r[key+'_mm'] for r in rows]
        bars = ax.bar(x+(j-1.5)*.203, vals, .19, color=COLORS[key], label=NAMES[key])
        for bar, value in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, value+.10, f'{value:.2f}',
                    ha='center', va='bottom', color=INK, fontsize=9, bbox=dict(fc='white', ec='none', pad=.15))
    ax.axhline(5, color='#bf4241', lw=1.4, ls='--', label='5 mm 目标', zorder=0)
    ax.set_ylim(0, max(6, max(max(r[k+'_mm'] for k in NAMES) for r in rows)+1))
    ax.set_xticks(x, [f"+{r['shift']:.1f} mm"+('  新起点' if r['cohort']=='new_start' else '') for r in rows])
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=5, frameon=False, fontsize=10)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=INK, pad=6)
    fig.text(.05, .065, '横轴为起点 X 偏移。中间三组用于设计反馈，两端为预留起点。每种动作每个起点一次，物理与几何检查另计。', color=INK, fontsize=10)
    fig.savefig(root/'placement.png', dpi=145)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6.4))
    fig.subplots_adjust(left=.26, right=.93, top=.78, bottom=.18)
    fig.text(.05, .90, 'X 反馈    /    跨网格、时间步和摩擦参数复核', color=INK, fontsize=19, weight='bold')
    fig.text(.05, .83, '起点 X 偏移 +1.1 mm    ·    各行开钳前的反馈只使用下放开始前的观测', color=INK)
    subset = [pairs[j] for j in (1,5,6,7,8,9,10)]
    y = np.arange(len(subset))
    for j, key in enumerate(('fixed', 'feedback')):
        bars = ax.barh(y+.32*(j-.5), [r[key+'_mm'] for r in subset], .28,
                       color=COLORS[key], label=NAMES[key])
        ax.bar_label(bars, fmt='%.2f', padding=5, color=INK, fontsize=10)
    ax.set_yticks(y, [f"{r['mesh']}×{r['mesh']}    {r['us']} μs    μ {r['mu']:.2f}" for r in subset])
    ax.invert_yaxis()
    ax.set_xlim(0, max(6., max(max(r['fixed_mm'], r['feedback_mm']) for r in subset)+1))
    ax.axvline(5, color='#bf4241', ls='--', label='5 mm 目标', zorder=0)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=INK, pad=8)
    ax.legend(loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(.5,-.08))
    fig.text(.04,.065,'落点平面误差 (mm)', color=INK)
    fig.savefig(root/'guards.png', dpi=145)
    plt.close(fig)


def publish(root, pairs):
    plot(root, pairs)
    replay(root)
