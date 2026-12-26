"""Visualize matched physical errors and the observed range over 20 noise seeds."""
import argparse
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt


def plot(root):
    with (root/'groups.csv').open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC'],
                         'axes.unicode_minus':False, 'font.size':11, 'text.color':'#19374b'})
    fig, (left,right) = plt.subplots(1,2,figsize=(13.5,6.3),gridspec_kw={'width_ratios':[1.95,1]})
    fig.subplots_adjust(left=.14,right=.97,top=.70,bottom=.20,wspace=.16)
    fig.text(.038,.905,'C7    /    按滑移速度选择备用轨迹',fontsize=21,weight='bold')
    fig.text(.04,.834,'仅改变一个物理条件    ·    M 组改变摩擦系数，X 组改变初始位置    ·    竖线分别标记验收上限和补偿切换点',color='#4d6476')
    y = np.arange(len(rows))
    for ax,heading in zip((left,right),('落点误差   /   mm','滑移速度   /   mm/s')):
        ax.set_ylim(len(y)-.55,-.55)
        ax.set_yticks(y)
        ax.spines[:].set_visible(False)
        ax.grid(axis='x',color='#e2eaf0',lw=.8)
        ax.tick_params(length=0,pad=7,colors='#435e70')
        ax.set_title(heading,loc='left',pad=16,fontsize=12,fontweight='bold')
        for k in y[1::2]:
            ax.axhspan(k-.5,k+.5,color='#f1f6f9',zorder=-2)
    left.set_yticklabels([f"{r['group']}    {float(r['mu']):.3f}  /  +{float(r['shift']):.2f}" for r in rows])
    left.set_xlim(0,max(8.3,max(float(r[k]) for k in ['base','fixed','strong'] for r in rows)+.6))
    left.axvline(5,color='#b23d39',ls='--',lw=1.5)
    for i,(key,label,color) in enumerate([('base','原轨迹','#8294ad'),('fixed','第 29 阶段固定补偿','#466a9d'),
                                          ('strong','始终加强补偿','#ce822f'),('adaptive','自适应回退','#00796e')]):
        v = [float(r[key]) for r in rows]
        left.scatter(v,y+(i-1.5)*.18,color=color,s=52 if i==3 else 30,label=label,zorder=4)
        if key=='adaptive':
            for j,value in enumerate(v):
                left.text(value+.14,j+.27,f'{value:.2f}',va='center',fontsize=9,color=color,weight='bold')
    left.legend(frameon=False,ncol=4,loc='upper left',bbox_to_anchor=(-.04,-.10),fontsize=10)
    right.set_yticklabels([])
    right.axvline(3.30,color='#b23d39',ls='--',lw=1.5)
    for j,r in enumerate(rows):
        lo,hi = float(r['min_slip']),float(r['max_slip'])
        right.plot([lo,hi],[j,j],lw=5,solid_capstyle='round',color='#117c72')
        right.text(.98,j,f"{r['strong_count']}/20",va='center',ha='right',fontsize=10,
                   transform=right.get_yaxis_transform())
    right.set_xlim(min(2.95,right.get_xlim()[0]),max(3.9,right.get_xlim()[1]+.2))
    right.set_xticks([3,3.15,3.30,3.45,3.60,3.75])
    fig.text(.04,.036,'行标注为摩擦系数 / 初始偏移（mm）。左图取种子 3001，右图线段为 20 个噪声种子的最小至最大值，数字为加强补偿次数。',color='#4d6476',fontsize=10)
    fig.savefig(root/'comparison.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    plot(ap.parse_args().root)
