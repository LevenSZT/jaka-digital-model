"""Comparison of full-grid trials and held-out sensor perturbations."""
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np


def plot(root):
    with (root/'runs.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
        'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#cadae5','text.color':'#183a4b','font.size':10})
    fig=plt.figure(figsize=(12.8,6.4))
    fig.text(.044,.905,'开钳修正量与柔性片放置结果',size=20,weight='bold')
    fig.text(.045,.835,'固定台架目标 (21, −32) mm。数字为末帧平面误差，橙色表示未通过全部判据。',size=11)
    ax=fig.add_axes([.105,.21,.37,.515])
    bar=fig.add_axes([.565,.21,.39,.515])
    ax.set_title('起点 +1.5 mm  ·  摩擦参数 0.85',loc='left',pad=16,weight='bold')
    ax.set_xlim(0,3)
    ax.set_ylim(6,0)
    arms=[(k,t) for k in ('C7','R7') for t in (100,50,25)]
    for i,(arm,t) in enumerate(arms):
        for j,mode in enumerate(('y6.95','y7.00','y7.05')):
            r=next(r for r in rows if r['arm']==arm and int(r['us'])==t and
                   r['shift']=='1.5' and r['profile']==mode)
            fail=r['qualified']!='True'
            e=float(r['error_mm'])
            color='#ffdbc9' if fail else plt.cm.BuGn(.16+.31*(5-e)/2)
            ax.add_patch(plt.Rectangle((j,i),1,1,facecolor=color,edgecolor='white',lw=3))
            ax.text(j+.5,i+.5,f"{e:.3f}"+(' *' if fail else ''),ha='center',va='center',size=13)
    ax.set(xticks=np.arange(3)+.5,xticklabels=['−6.95','−7.00','−7.05'],
           yticks=np.arange(6)+.5,yticklabels=[f'{k}   {t} µs' for k,t in arms],
           xlabel='Y 修正量 (mm)，X 固定为 −1 mm')
    ax.tick_params(length=0)
    fig.text(.105,.065,'* 距离合格，静置失败。',color='#964226')
    bar.set_title('起点 +1.1 mm  ·  C7  ·  100 µs  ·  7×7 节点',loc='left',pad=16,weight='bold')
    for i,mu in enumerate(('0.8','0.85')):
        for j,mode in enumerate(('clean','noise','delay','both')):
            r=next(r for r in rows if r['mu']==mu and r['profile']==mode and r['mesh']=='7')
            e=float(r['error_mm'])
            x=j-.18+.36*i
            bar.bar(x,e,width=.32,color=('#7797ab','#086f6a')[i],
                    label=('μ = '+mu) if j==0 else None)
            fail=r['qualified']!='True'
            bar.text(x,e+.26,f'{e:.3f}'+('!' if fail else ''),ha='center',size=9,
                     color='#b0410f' if fail else '#183a4b')
    bar.set(xticks=range(4),xticklabels=['未扰动','噪声','延迟 10 ms','延迟 + 噪声'],
            ylim=(0,11.6),ylabel='平面误差 (mm)')
    bar.axhline(5,ls='--',lw=1,color='#ad501f')
    bar.legend(frameon=False,loc='upper left',ncol=2)
    fig.text(.565,.065,'! 低于 5 mm 的两组失败均因开钳结束时仍有接触。',color='#964226')
    fig.savefig(root/'release.png',dpi=130)


if __name__=='__main__':
    plot(Path(sys.argv[1]))
