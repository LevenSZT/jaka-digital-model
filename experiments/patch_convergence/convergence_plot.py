"""Static diagnostics of the frozen controller across the two sweeps."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

INK, GREEN, RED = '#183348', '#00786e', '#b83d42'
TINT = ['#2876af', GREEN, '#b95b13']
NS, US = (7, 9, 11), (100, 50, 25)


def matrix_plot(ax, grid, title, cols, rows):
    ax.set_title(title, loc='left', color=INK, pad=16, weight='bold')
    for i, line in enumerate(grid):
        for j, r in enumerate(line):
            ok = r['qualified']
            color = GREEN if ok else RED
            ax.add_patch(plt.Rectangle((j-.47, i-.46), .94, .92,
                         color='#e0f3ee' if ok else '#fbe7e3', lw=0))
            ax.text(j, i-.09, f"{r['error_mm']:.2f}", color=color, ha='center',
                    va='center', fontsize=17, weight='bold')
            label = '通过' if ok else ('落点超差' if r['contact'] and r['geometry'] else '检查失败')
            ax.text(j, i+.22, label, ha='center', va='center', fontsize=10, color=color)
    ax.set_xticks(range(3), cols)
    ax.set_yticks(range(3), rows)
    ax.set_xlim(-.5, 2.5)
    ax.set_ylim(2.5, -.5)
    ax.tick_params(length=0, pad=6, colors=INK)
    ax.spines[:].set_visible(False)


def plot(root, data, pairs, trial):
    plt.rcParams.update({'font.family': ['Microsoft YaHei', 'DejaVu Sans'],
                         'axes.unicode_minus': False, 'font.size': 11})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.9))
    fig.subplots_adjust(left=.08, right=.97, bottom=.235, top=.71, wspace=.30)
    fig.text(.04, .89, '柔性片放置    /    同一条控制策略的两组复核', fontsize=19, weight='bold', color=INK)
    fig.text(.04, .81, 'C7 左钳    ·    搬运预补偿 (+4, +4) mm    ·    单元格为最终平面误差 (mm)', color=INK)
    matrix_plot(a, [[data[trial(n, u)][0] for u in US] for n in NS],
                '01   网格与步长    /    μ = 0.85，起点 +1.1 mm',
                [f'{u} μs' for u in US], [f'{n}×{n}' for n in NS])
    matrix_plot(b, [[data[trial(9, 100, m, x)][0] for m in (.8, .85, .9)] for x in (1., 1.1, 1.2)],
                '02   起点与摩擦    /    9×9，100 μs',
                ['μ 0.80', 'μ 0.85', 'μ 0.90'], ['+1.0 mm', '+1.1 mm', '+1.2 mm'])
    fig.text(.04, .10, '通过要求物理检查、几何审计和落点误差 ≤ 5 mm。两图共享 9×9、100 μs、μ 0.85、+1.1 mm 这一组。', color=INK)
    fig.text(.04, .045, '每格一次确定性仿真。通过数量仅描述所选工况，不估计实际成功概率。', color=INK, fontsize=10)
    fig.savefig(root/'matrix.png', dpi=145)
    plt.close(fig)

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 6.1), gridspec_kw={'width_ratios': [1, 1.05]})
    fig.subplots_adjust(left=.07, right=.97, bottom=.23, top=.745, wspace=.32)
    fig.text(.04, .89, '数值敏感性    /    落点移动与形状变化', fontsize=19, weight='bold', color=INK)
    fig.text(.04, .81, '左图以目标为原点，折线按时间步从粗到细连接。右图比较同一网格相邻步长的末态差异。', color=INK)
    a.set_title('落点相对目标的偏移 (mm)', loc='left', color=INK, pad=10)
    a.add_patch(Circle((0, 0), 5, ec='#8b9fb2', fc='#eff6f8', ls='--'))
    a.axhline(0, color='#bdccd5', lw=.8)
    a.axvline(0, color='#bdccd5', lw=.8)
    a.scatter(0, 0, marker='+', c=INK, s=85)
    a.set_aspect('equal')
    radius = 6.35
    for n, color in zip(NS, TINT):
        endpoints = np.array([data[trial(n, u)][1][-1, :2] for u in US]) - [21, -32]
        radius = max(radius, np.max(np.abs(endpoints))+.7)
        a.plot(*endpoints.T, c=color, lw=1.3, label=f'{n}×{n}')
        for xy, marker in zip(endpoints, ('o', 's', '^')):
            a.scatter(*xy, marker=marker, color=color, edgecolor='white', s=77, zorder=4)
    a.set(xlim=(-radius, radius), ylim=(-radius, radius), xlabel='ΔX (mm)', ylabel='ΔY (mm)')
    a.legend(frameon=False, loc='upper center', ncol=3, fontsize=9)
    step = [r for r in pairs if r['axis'] == 'step']
    y = np.arange(len(step))
    b.set_title('相邻时间步的差异 (mm)', loc='left', color=INK, pad=10)
    for key, delta, color, label in (('endpoint_xy_mm', -.18, GREEN, '中心 XY 位移'),
                                     ('end_rms_mm', .18, '#536e9e', '材料点三维 RMS')):
        bars = b.barh(y+delta, [r[key] for r in step], .33, color=color, label=label)
        b.bar_label(bars, fmt='%.2f', padding=4, fontsize=9, color=INK)
    b.set_yticks(y, [f'{n}×{n}    {u}→{v} μs' for n in NS for u, v in zip(US, US[1:])], fontsize=9)
    b.invert_yaxis()
    b.margins(x=.22, y=.02)
    b.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.10), ncol=2, fontsize=9)
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=INK)
    fig.text(.04, .078, '圆形 100 μs    /    方形 50 μs    /    三角 25 μs    ·    虚线圈半径 5 mm', color=INK, fontsize=10)
    fig.text(.04, .035, 'RMS 在 21×21 个对应材料点上计算，包含平移、旋转和变形。', color=INK, fontsize=10)
    fig.savefig(root/'resolution.png', dpi=145)
    plt.close(fig)


    fig, axes = plt.subplots(1, 3, figsize=(13, 5.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=.07, right=.98, bottom=.23, top=.68, wspace=.10)
    fig.text(.035, .88, '同一时刻，三种网格的薄片中心相隔多远？', color=INK, fontsize=19, weight='bold')
    fig.text(.035, .80, '纵轴取三对中心 XY 距离的最大值。每 5 ms 一点，时间以开钳开始为零点。', color=INK)
    import csv
    with (root/'events.csv').open(encoding='utf-8-sig') as f:
        marks = {r['phase']: float(r['relative_ms']) for r in csv.DictReader(f)
                 if r['id'] == trial(9, 100).name and r['relative_ms'] != ''}
    max_spread = 0.
    for ax, us in zip(axes, US):
        xy = np.stack([data[trial(n, us)][1][:, :2] for n in NS])
        spread = np.max(np.linalg.norm(xy-np.roll(xy, 1, axis=0), axis=2), axis=0)
        time = marks['final'] - 5*np.arange(len(spread))[::-1]
        ax.set_title(f'{us} μs', color=INK, weight='bold', pad=12)
        ax.axvspan(marks['lift_end'], marks['transfer_end'], color='#eaf2fb')
        ax.axvspan(marks['transfer_end'], 0, color='#e2f3ed')
        ax.axvline(0, color=RED, lw=1, ls='--')
        ax.plot(time, spread, color='#205886', lw=2)
        ax.grid(axis='y', color='#dae5ec', lw=.6)
        ax.set_xlim(marks['hold_end'], 240)
        max_spread = max(max_spread, spread.max())
        ax.set_xticks([-600,-400,-200,0,200])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=INK)
        ax.set_xlabel('相对时间 (ms)')
    axes[0].set_ylim(0, 1.08*max_spread)
    axes[0].set_ylabel('最大间距 (mm)')
    fig.text(.035, .058, '浅蓝为横移，浅绿为下放，红线为开钳。显示提起开始至开钳后 240 ms，最终静置结果见汇总表。', color=INK)
    fig.savefig(root/'timing.png', dpi=145)
    plt.close(fig)
