"""Plot paired errors and the independent extended-rest diagnostic."""
from pathlib import Path
import csv
import json
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(root):
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
        'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#cadae5','text.color':'#183a4b','font.size':10})
    with (root/'pairs.csv').open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))

    def order(row):
        arm,us,mu,shift,mode=row['id'].split('_')
        return float(shift),float(mu),-int(us),mode,arm

    rows.sort(key=order)
    fig=plt.figure(figsize=(13.6,8.1))
    fig.text(.04,.927,'开钳反馈对落点的影响',weight='bold',size=20)
    fig.text(.04,.875,'每行配对试验的开钳前记录完全一致。目标固定在台架 (21, −32) mm，落点阈值为 5 mm。',size=11)
    ax=fig.add_axes([.236,.128,.363,.645])
    ax.axvspan(0,5,fc='#eef8f6')
    ax.axvline(5,ls='--',lw=1.2,color='#b75b2a')
    labels=[]
    for i,row in enumerate(rows):
        arm,us,mu,shift,mode=row['id'].split('_')
        labels.append(f"{arm}    {int(us):3} µs    {mu}    {shift}    "+('混合' if mode=='hybrid' else '反馈'))
        x,y=float(row['base_mm']),float(row['new_mm'])
        color='#077e73' if row['new_pass']=='True' else '#c14c23'
        ax.plot([x,y],[i,i],lw=2,color='#a5bbc9')
        ax.scatter(x,i,s=87,facecolors='white',edgecolors='#577591',zorder=3,lw=1.5)
        ax.scatter(y,i,s=29,color=color,zorder=4)
        ax.text(7.52,i,f"{y:.2f}"+(' *' if row['failure']=='resting' else ''),
                color=color,va='center',size=9)
    ax.set(yticks=range(len(rows)),yticklabels=labels,ylim=(len(rows)-.4,-.6),
           xlim=(0,8.65),xlabel='末帧中心误差 (mm)')
    ax.set_xticks(np.arange(8))
    ax.grid(axis='x',color='#deebef',lw=.6)
    ax.tick_params(axis='y',length=0,pad=12)
    fig.text(.055,.803,'配置    步长    摩擦参数    X 偏移 (mm)    策略',weight='bold')
    fig.text(.305,.803,'空心圈为对照，实心点与数字为新结果',weight='bold')
    data=json.loads((root/'diag/windows.json').read_text())
    t=np.array(list(map(int,data)))
    span=np.array([r['span_mm'] for r in data.values()])
    for k in range(2):
        sub=fig.add_axes([.68,.565-k*.408,.278,.211])
        sub.set_xlim(-6,506)
        sub.grid(color='#deebef',lw=.6)
        if not k:
            sub.set_title('R7 静置复查   /   50 ms 窗内位移极差',loc='left',weight='bold')
            for j,col in enumerate(('#385bad','#168574','#b85527')):
                sub.plot(t,span[:,j],'.-',label='XYZ'[j],color=col)
            sub.axhline(.2,ls='--',color='#92372b',lw=1)
            sub.legend(frameon=False,ncol=3)
            sub.set_ylabel('极差 (mm)')
        else:
            sub.set_title('同一条轨迹   /   平面误差',loc='left',weight='bold')
            sub.plot(t,[r['distance_mm'] for r in data.values()],'.-',color='#097c75')
            sub.set_ylabel('距离 (mm)')
            sub.set_ylim(4.0,5.1)
            sub.axhline(5,ls='--',color='#b75b2a',lw=1)
        sub.set_xlabel('额外观察时长 (ms)')
    fig.text(.045,.035,'绿色通过，橙色未通过。* 表示距离合格但仍未静止。右图延长观察仅用于诊断，不改变原判定。',size=10)
    fig.savefig(root/'feedback.png',dpi=135)


if __name__=='__main__':
    plot(Path(sys.argv[1]))
