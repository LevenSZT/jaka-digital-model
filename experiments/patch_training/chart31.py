"""Plots use physical results and paired observation replays on separate axes."""
import csv
from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt


def plot(root):
    with (root/'groups.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC'],
                         'axes.unicode_minus':False,'font.size':11,'text.color':'#173448'})
    fig,(a,b)=plt.subplots(2,1,figsize=(12.6,7.6),gridspec_kw={'height_ratios':[1.6,1]})
    fig.subplots_adjust(left=.09,right=.96,bottom=.15,top=.80,hspace=.25)
    fig.text(.047,.926,'C7   /   临界滑移区的放置误差与选择稳定性',fontsize=20,weight='bold')
    fig.text(.048,.873,'上图为三条物理轨迹及种子 3101 的实际选择。下图按各组 100 个测量噪声种子重放决策。',color='#536b7c')
    x=np.arange(len(rows))
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6,colors='#466074')
        ax.set_xlim(-.5,len(x)-.5)
        ax.grid(axis='y',color='#dae5e9')
        ax.set_axisbelow(True)
    a.axhline(5,ls='--',color='#c44b32',lw=1.5)
    for j,(k,label,color) in enumerate([('base','原轨迹','#9cadc0'),('fixed','固定补偿','#4b70a4'),('strong','加强补偿','#e6a44e')]):
        a.scatter(x+(j-1)*.20,[float(r[k]) for r in rows],s=75,c=color,label=label)
    pos=[i+({'base':-.20,'strong':.20}[r['initial']]) for i,r in enumerate(rows)]
    a.scatter(pos,[float(r['initial_mm']) for r in rows],s=190,facecolors='none',edgecolors='#132e42',lw=1.6,label='本次选择')
    a.set_ylabel('落点误差（mm）')
    a.set_xticks([])
    a.set_ylim(0,max(8.6,max(float(r[k]) for k in ('base','fixed','strong') for r in rows)+.6))
    a.legend(ncol=4,frameon=False,loc='lower left',bbox_to_anchor=(0,.98))
    for dx,k,label,color in [(-.17,'original_ok','单门限','#157f76'),(.17,'band_ok','双门限候选','#66538d')]:
        bars=b.bar(x+dx,[int(r[k]) for r in rows],width=.32,label=label,color=color)
        b.bar_label(bars,padding=2,fontsize=9)
    b.set_xticks(x,[r['mu'] for r in rows])
    b.set_yticks([0,50,100])
    b.set_ylim(0,122)
    b.set_ylabel('合格选择次数')
    b.set_xlabel('摩擦系数')
    b.legend(ncol=2,frameon=False,loc='lower left',bbox_to_anchor=(0,.98))
    fig.text(.05,.035,'红虚线为 5 mm 验收上限。回放复用同一组物理落点，不能作为独立物理试验次数。',color='#526c7c')
    fig.savefig(root/'comparison.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    plot(parser.parse_args().root)
