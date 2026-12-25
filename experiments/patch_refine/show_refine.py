"""Offline phase comparison and mesh/time-step sensitivity."""
import argparse
from pathlib import Path
from verify_refine import locate, archived, matrix, arrays, read
from experiments.patch_incremental.publish import paired_view
import numpy as np

PHASES=('replica','release','withdraw','lower','contact')
LABELS=('局部近似','只修正开钳','只修正撤离','只修正下放','三段均修正')
COLORS=('#9c4e2e','#da8347','#e4ad73','#20988d','#13596b')


def views(root,archive):
    def slow(phase):
        return locate(root/phase,'slow_B')[1]
    full=archived(archive,matrix()['slow_B'])
    selection=[(full,'① A · 完整规划'),(slow('contact'),'① B · 修正三段'),
               (slow('replica'),'② A · 仅局部近似'),(slow('lower'),'② B · 只修正下放'),
               (slow('release'),'③ A · 只修正开钳'),(slow('withdraw'),'③ B · 只修正撤离')]
    for key,label in [('center_B','④ A · 9×9 / 100 μs'),('g9u50_B','④ B · 9×9 / 50 μs'),
                      ('g11u100_B','⑤ A · 11×11 / 100 μs'),('g11u50_B','⑤ B · 11×11 / 50 μs')]:
        selection.append((locate(root/'contact',key)[1],label))
    paired_view(root,selection,title='C7 · 下放轨迹与释放误差',
        guide='①–③ 固定 20 ms 延迟，选第 ② 对比较下放修正前后。④–⑤ 固定 10 ms 延迟，对比积分步长。小图显示最终落点。',
        legend=('A 组','B 组'),toggle='同帧切换 A / B')


def plot(root,archive):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC'],
                         'axes.unicode_minus':False,'font.size':11})
    base=arrays(archived(archive,matrix()['slow_B']))[0]
    fig,(left,right)=plt.subplots(1,2,figsize=(12,5.3),gridspec_kw={'width_ratios':[1,1.38]})
    fig.subplots_adjust(top=.75,bottom=.15,left=.115,right=.97,wspace=.22)
    fig.text(.035,.9,'下放阶段的微小偏差会改变释放后的落点',weight='bold',fontsize=18,color='#163449')
    fig.text(.035,.82,'C7 左臂   /   20 ms 延迟   /   9 × 9 柔性片   /   100 μs 积分步长   /   同一修正指令',color='#54687a')
    left.axvline(5,color='#813116',ls='--',lw=1.4)
    for i,(key,label,color) in enumerate(zip(PHASES,LABELS,COLORS)):
        idx,path=locate(root/key,'slow_B')
        left.barh(i,idx['error_mm'],height=.57,color=color)
        left.text(idx['error_mm']+.08,i,f"{idx['error_mm']:.3f}",va='center',fontsize=10)
        if key in ('replica','lower','contact'):
            data=arrays(path)[0]
            cut=read(path/'result.json')['phase_start']['lower']
            time=(np.arange(len(data))-cut)*.1
            delta=np.linalg.norm(data[:,3:6]-base[:,3:6],axis=1)
            right.plot(time,delta,color=color,label=label,lw=2.3,ls='--' if key=='contact' else '-')
    left.set(yticks=range(len(LABELS)),yticklabels=LABELS,xlim=(0,6.45),xlabel='最终落点偏差 (mm)   ·   虚线为 5 mm 上限')
    left.invert_yaxis()
    right.axvspan(180,265,color='#dbe3ec',alpha=.6)
    right.text(222,3,'开钳',ha='center',color='#435c74')
    right.set(xlim=(0,520),ylim=(-.1,3.3),xlabel='自下放开始的时间 (ms)',ylabel='与完整规划的薄片中心距离 (mm)')
    right.legend(loc='upper left',frameon=False,fontsize=10)
    for ax in (left,right):
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.grid(axis='x',alpha=.15)
        ax.set_axisbelow(True)
    fig.savefig(root/'comparison.png',dpi=135)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('archive',type=Path)
    args=p.parse_args()
    plot(args.out,args.archive)
    views(args.out,args.archive)
