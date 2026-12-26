"""Plot audited results only. One marker per physical condition and policy."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def rows(file):
    with file.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def plot(root):
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC'],
                         'axes.unicode_minus':False, 'font.size':11, 'text.color':'#19374b'})
    faults = rows(root/'faults.csv')
    pairs = rows(root/'comparisons.csv')
    fig, ax = plt.subplots(figsize=(12.8,6.6))
    fig.subplots_adjust(left=.08,right=.98,bottom=.24,top=.75)
    fig.text(.044,.91,'C7   /   反馈失效时，备用轨迹能否把柔性片放进目标区？',fontsize=19,weight='bold')
    fig.text(.045,.841,'落点到目标中心的距离（mm）    ·    越低越好    ·    虚线为 5 mm 验收上限',color='#476578')
    colors = ['#93a7ba','#3463a2','#bb7837','#077761']
    labels = ['原轨迹','备用轨迹（20 ms）','探索方案（20 ms）','正常反馈（15 ms）']
    x = np.arange(5)
    first = [faults[0]['old_mm'],faults[0]['error_mm'],pairs[-1]['error_mm'],faults[-1]['error_mm']]
    for i, method in enumerate(('base','backup','second','feedback')):
        group = [p for p in pairs if p['method']==method and p['group']!='center']
        if [p['group'] for p in group] != list('ABCD'):
            raise ValueError('Incomplete series')
        values = np.array([first[i]]+[p['error_mm'] for p in group], dtype=float)
        bars = ax.bar(x+.21*(i-1.5), values, width=.19, color=colors[i],label=labels[i],zorder=3)
        for b, v in zip(bars, values):
            ax.text(b.get_x()+b.get_width()/2,v+.12,f'{v:.2f}',fontsize=9,ha='center',zorder=5,
                    color='#a53428' if v>5 else '#1e4355')
    ax.axhline(5,color='#ba453b',ls='--',lw=1.3,zorder=2)
    ax.axvspan(-.5,.5,color='#edf4f8',zorder=0)
    ax.set_xlim(-.55,4.55)
    ax.set_ylim(0,max(7.6,ax.get_ylim()[1]+.5))
    ax.set_xticks(x,['标准工况\n0.80  /  +1.10']+
                  [f"{p['group']}\n{float(p['mu']):.2f}  /  +{float(p['shift']):.2f}"
                   for p in pairs if p['method']=='base'])
    ax.grid(axis='y',color='#e2eaf0',zorder=1)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6,colors='#466074')
    ax.legend(frameon=False,ncol=4,loc='lower left',bbox_to_anchor=(-.028,1.008),fontsize=10)
    fig.text(.046,.084,'横轴标注摩擦系数 / 初始偏移（mm）。标准工况下的五种异常共用同一物理条件，图中合并展示。',color='#486274')
    fig.text(.046,.035,'A 至 D 使用固定仿真时刻比较。探索方案在观察上述结果后提出，仍需独立复验。',color='#486274')
    fig.savefig(root/'comparison.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    plot(ap.parse_args().out)
