"""Stage 27 paired WebGL replay and result charts, locally generated."""
import argparse
from pathlib import Path
import numpy as np
from audit_fixed import locate, record, held_path, arrays, GROUPS, STEPS
from experiments.patch_incremental.publish import paired_view
from protocol import rows


def views(out,previous,models):
    def fixed(group,us):
        return record(out,previous,group,us)[0]
    selection=[
        (locate(models.parent,'slow_B')[1],'① A · 20 ms / 原近似'),
        (locate(out/'projection','slow_B')[1],'① B · 20 ms / 一次修正'),
        (fixed('common9',25),'② A · 同一轨迹 / 9×9'),
        (fixed('common11',25),'② B · 同一轨迹 / 11×11'),
        (fixed('native11',100),'③ A · 11×11 / 100 μs'),
        (fixed('native11',25),'③ B · 11×11 / 25 μs'),
        (fixed('rest9',100),'④ A · 静置 / 100 μs'),
        (fixed('rest9',25),'④ B · 静置 / 25 μs'),
        (held_path(out,2701,'full')[1],'⑤ A · 新噪声 / 完整'),
        (held_path(out,2701,'projected')[1],'⑤ B · 新噪声 / 一次修正')]
    paired_view(out,selection,title='C7 · 轨迹修正与仿真精度',
        guide='① 下放修正　② 固定 25 μs 改变网格　③④ 固定控制指令改变步长　⑤ 新噪声下预留 5 ms。小图显示最终落点。',
        legend=('A 组','B 组'),toggle='同帧切换 A / B')


def charts(out,previous):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC'],
                         'axes.unicode_minus':False,'font.size':11})
    data=rows(out/'fixed.csv')
    hist=rows(out/'projected.csv')
    colors=['#18776a','#c15733','#535e9a','#a97a28']
    labels=['共用轨迹 · 9×9','共用轨迹 · 11×11','原超差例 · 11×11','原静置例 · 9×9']
    fig,(ax,bx)=plt.subplots(1,2,figsize=(13,5.6),gridspec_kw={'width_ratios':[1.2,1]})
    fig.subplots_adjust(top=.73,bottom=.14,left=.07,right=.98,wspace=.23)
    fig.text(.04,.90,'固定控制指令后的步长敏感性',size=19,weight='bold',color='#153a4a')
    fig.text(.04,.815,'C7 左臂柔性片搬运    /    组内只改变积分步长    /    前两组的关节轨迹与钳瓣指令相同',color='#486274')
    for i,(group,label) in enumerate(zip(GROUPS,labels)):
        series=[next(r for r in data if r['group']==group and int(r['us'])==us) for us in STEPS]
        y=[float(r['error_mm']) for r in series]
        x=np.arange(3)+(i-1.5)*.203
        ax.bar(x,y,width=.187,color=colors[i],label=label)
        for xi,yi in zip(x,y):
            ax.text(xi,yi+.07,f'{yi:.2f}',ha='center',size=8.8)
    ax.set(xticks=range(3),xticklabels=['100 μs','50 μs','25 μs'],ylabel='最终 XY 偏差 (mm)',ylim=(0,max(6.,max(float(r['error_mm']) for r in data))*1.34))
    ax.legend(ncol=2,frameon=False,fontsize=9.5,loc='upper left')
    ax.axhline(5,color='#863e26',ls='--',lw=1.2)
    for i,us in enumerate(STEPS):
        path=record(out,previous,'rest9',us)[0]
        z=arrays(path)[0][-100000//us:,5]
        bx.plot(np.arange(1-len(z),1)*us*.001,z-z[-1],label=f'{us} μs',color=colors[i],lw=1.7)
    bx.axvspan(-50,0,color='#cfdce4',alpha=.38)
    bx.set(xlim=(-100,0),xlabel='相对原终点的时间 (ms)',ylabel='相对各自终点的中心高度 (mm)')
    bx.legend(loc='best',frameon=False,ncol=3,fontsize=9)
    bx.set_title('原静置例 · 阴影为最后 50 ms',size=12)
    for panel in (ax,bx):
        panel.grid(axis='y',alpha=.19)
        panel.spines[['top','right']].set_visible(False)
        panel.tick_params(length=0,pad=6)
        panel.set_axisbelow(True)
    fig.savefig(out/'sensitivity.png',dpi=135)
    plt.close(fig)
    fig,panels=plt.subplots(1,3,figsize=(12,5))
    fig.subplots_adjust(top=.72,bottom=.16,left=.065,right=.98,wspace=.19)
    fig.text(.04,.90,'同一条机械臂轨迹，薄片落在了哪里？',weight='bold',size=18,color='#163449')
    fig.text(.04,.813,'相对目标的 XY 偏差 (mm)   /   虚线圆为 5 mm 允许范围   /   连线表示两种网格的落点间距',color='#486274')
    for ax,step in zip(panels,STEPS):
        points=[]
        for group in ('common9','common11'):
            r=next(r for r in data if r['group']==group and int(r['us'])==step)
            points.append((float(r['x_mm'])-21,float(r['y_mm'])+32))
        ax.add_patch(plt.Circle((0,0),5,ec='#6c8191',ls='--',fc='#f1f6f8'))
        ax.axhline(0,c='#ccdae1',lw=1)
        ax.axvline(0,c='#ccdae1',lw=1)
        ax.plot(*zip(*points),c='#7390a3',lw=1.6)
        for i,(x,y) in enumerate(points):
            ax.scatter(x,y,color=colors[i],s=55,zorder=4)
            ax.annotate(('9×9','11×11')[i],(x,y),xytext=(0,10 if y>=0 else -17),
                        textcoords='offset points',ha='center',color=colors[i],weight='bold')
        gap=np.linalg.norm(np.subtract(*points))
        ax.set(xlim=(-7,7),ylim=(-6,6),xticks=[-5,0,5],yticks=[-5,0,5],aspect='equal',
               title=f'{step} μs    /    间距 {gap:.2f} mm',xlabel='ΔX (mm)')
        ax.spines[['top','right']].set_visible(False)
    panels[0].set_ylabel('ΔY (mm)')
    fig.savefig(out/'landing_xy.png',dpi=125)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5.6))
    fig.subplots_adjust(left=.21,top=.76,right=.96,bottom=.12)
    fig.text(.04,.91,'下放修正能否改善落点？',size=18,weight='bold',color='#163449')
    fig.text(.04,.83,'同条件离线回放    /    虚线为落点上限    /    静置等物理条件单独验收',color='#486274')
    ax.axvline(5,color='#a35236',ls='--',lw=1.4)
    ordered=['slow_B','fast_B','center_B','jitter2401_B','jitter2402_B','g11u100_B','new1_B','new3_B']
    names=['20 ms','5 ms','10 ms','抖动 2401','抖动 2402','11×11','起点 +0.95 mm','起点 +1.15 mm']
    points=[next(r for r in hist if r['case']==key) for key in ordered]
    for i,row in enumerate(points):
        ax.plot([float(row[k]) for k in ('local_mm','error_mm')],[i,i],color='#a2b6c1',lw=2)
        if row['failure']:
            ax.text(1.,i,{'resting':'静置失败','target':'落点超差'}.get(row['failure'],row['failure']),
                    color='#a24a29',ha='center',va='center',size=10)
    for k,label,color,marker in [('local_mm','原近似','#be6031','o'),('error_mm','一次修正','#137669','D')]:
        ax.scatter([float(v[k]) for v in points],range(8),facecolors='none' if marker=='o' else color,
                   edgecolors=color,label=label,s=105 if marker=='o' else 26,marker=marker,zorder=5)
    ax.set(ylim=(7.6,-.6),xlim=(0,6.6),yticks=range(8),yticklabels=names,xlabel='最终 XY 偏差 (mm)')
    ax.legend(loc='upper right',frameon=False)
    ax.grid(axis='x',alpha=.2)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(length=0,pad=7)
    fig.savefig(out/'projection.png',dpi=135)
    plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('out','previous','models'):
        ap.add_argument(name,type=Path)
    ap.add_argument('--charts-only',action='store_true')
    args=ap.parse_args()
    charts(args.out,args.previous)
    if not args.charts_only:
        views(args.out,args.previous,args.models)
