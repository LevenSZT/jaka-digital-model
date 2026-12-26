"""Local read-only plots of the measured station and arc command windows."""
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import csv


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))

plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC'],
                     'axes.unicode_minus':False,'font.size':11})
INK='#163449'
GREEN='#13766a'
ORANGE='#bc542e'
BLUE='#40699d'


def motion(root):
    data=rows(root/'arm_phases.csv')
    fig,axes=plt.subplots(2,1,figsize=(12.7,5.6),sharex=True)
    fig.subplots_adjust(top=.76,left=.13,right=.96,bottom=.16,hspace=.28)
    fig.text(.035,.91,'双臂何时同时运动？',size=19,weight='bold',color=INK)
    fig.text(.035,.82,'弧形件双目标路线 05    /    关节指令时间轴    /    浅色为单侧运动，深蓝为两侧同时运动，橙色为提起、横移和下放',color='#486274')
    for ax,name in zip(axes,['C7','R7']):
        series=[r for r in data if r['key']==name+'-arc05']
        for r in series:
            t=int(r['begin_ms'])/1000
            width=int(r['duration_ms'])/1000
            if r['carry']=='True':
                ax.axvspan(t,t+width,facecolor='#fbe6d9',alpha=.85)
            if int(r['right_ms']):
                if int(r['both_ms'])!=int(r['duration_ms']):
                    raise ValueError('Partial shared phase')
                ax.barh([0,1],width,left=t,color=BLUE,height=.46)
            elif int(r['left_ms']):
                if int(r['left_ms'])!=int(r['duration_ms']):
                    continue
                ax.barh(1,width,left=t,color=ORANGE if r['carry']=='True' else '#8dbdc0',height=.46)
        ax.set(yticks=[1,0],yticklabels=[name+'  左侧',name+'  右侧'],xlim=(0,25),ylim=(-.45,1.7))
        ax.spines[['top','right','left','bottom']].set_visible(False)
        ax.grid(axis='x',alpha=.15)
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=7)
    axes[-1].set_xlabel('仿真时间 (s)    ·    仅绘制整个阶段都在运动的区间，省略开钳中的短动作')
    fig.savefig(root/'coordination.png',dpi=125)
    plt.close(fig)


def budget(root):
    data=rows(root/'measurements.csv')
    main=[r for r in data if r['case'].startswith('center') and r['job']=='archive']
    browser=[r for r in data if r['job']!='archive' and r['case']=='center_P']
    if browser:
        main.insert(1,browser[0])
    labels={'P':'一次修正','D':'下放逆解','L':'局部近似'}
    fig,(ax,bx)=plt.subplots(1,2,figsize=(12.2,4.9),gridspec_kw={'wspace':.16})
    fig.subplots_adjust(left=.155,right=.96,top=.71,bottom=.16)
    fig.text(.035,.90,'同一观测下的计算耗时与放置结果',size=18,weight='bold',color=INK)
    fig.text(.035,.81,'C7    /    指定包在下放后 10 ms 到达    /    15 ms 前完成反馈与规划才可修正    /    竖虚线为各项上限',color='#486274')
    for panel,key,limit,title in [(ax,'elapsed_ms',5,'反馈与规划实耗 (ms)'),(bx,'error_mm',5,'落点偏差 (mm)')]:
        panel.axvline(limit,ls='--',color='#824c30',lw=1.5)
        for i,r in enumerate(main):
            v=float(r[key])
            panel.barh(i,v,height=.5,color=GREEN if v<=limit else ORANGE)
            x=max(v,limit) if key=='elapsed_ms' and v<limit else v
            panel.annotate(f'{v:.2f}',(x,i),xytext=(6,0),textcoords='offset points',va='center')
        panel.set(yticks=range(len(main)),xlim=(0,max(5,max(float(r[key]) for r in main))*1.23),xlabel=title)
        panel.invert_yaxis()
        panel.tick_params(length=0,pad=7)
        panel.spines[['top','right','left']].set_visible(False)
        panel.grid(axis='x',alpha=.15)
        panel.set_axisbelow(True)
    ax.set_yticklabels([labels[r['case'][-1]]+(' · 网页' if r['job']!='archive' else '') for r in main])
    bx.set_yticklabels([])
    fig.savefig(root/'budget.png',dpi=125)
    plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    root=ap.parse_args().root
    motion(root)
    budget(root)
