"""Build the presentation figures from validated CSV only."""
import sys
from pathlib import Path
from protocol import rows, read
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                     'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
ink,teal,rust,red='#143647','#00786e','#be692f','#bd3a39'
plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink})


def draw(root):
    records=rows(root/'runs.csv')
    groups=read(root/'summary.json')['groups']
    def title(fig,headline,detail):
        fig.text(.055,.915,headline,weight='bold',size=18)
        fig.text(.055,.856,detail,color='#4f6977')
    def errorplot(ax,conditions,ticks,labels,colors,offset=.18):
        x=np.arange(len(ticks))
        for i,values in enumerate(conditions):
            bars=ax.bar(x+offset*(-1 if i==0 else 1),values,width=offset*1.9,color=colors[i],label=labels[i])
            ax.bar_label(bars,padding=3,fontsize=10,fmt='%.2f')
        ax.axhline(5,linestyle='--',color=red,lw=1.3,zorder=0,label='落点阈值 5 mm')
        ax.set_xticks(x,ticks)
        ax.set_ylabel('末态平面误差 (mm)')
        ax.set_ylim(0,max(6.4,max(max(v) for v in conditions)+.8))
        ax.legend(frameon=False,ncol=3,loc='lower left',bbox_to_anchor=(0,1))
        ax.tick_params(length=0,pad=8)
        ax.spines[['left','bottom']].set_visible(False)
    fig,ax=plt.subplots(figsize=(11,6.7))
    fig.subplots_adjust(left=.09,right=.96,bottom=.20,top=.72)
    title(fig,'指定观测包能否按时使用？','C7   /   9 × 9 网格   /   100 μs   /   每种扰动 3 组配对，模拟决策截止 20 ms')
    x=np.arange(4)
    for i,(mode,label,color) in enumerate([('A','A · 旧观测',rust),('B','B · 等指定包',teal)]):
        for j,k in enumerate(['jitter','reorder','loss','timeout']):
            z=groups[k+'_'+mode]
            pos=j+(i-.5)*.39
            ax.bar(pos,z['inside'],width=.36,facecolor='none',edgecolor=color,linestyle='--')
            ax.bar(pos,z['passed'],width=.36,color=color,label=label if j==0 else None)
            ax.text(pos,z['inside']+.08,str(z['passed'])+'/3',ha='center',weight='bold',color=color)
    ax.set_ylim(0,3.7);ax.set_yticks([0,1,2,3]);ax.set_ylabel('综合通过数')
    ax.set_xticks(x,['随机抖动','乱序到达','连续丢包','计算超时'])
    ax.legend(frameon=False,ncol=2,loc='lower left',bbox_to_anchor=(0,1))
    ax.tick_params(length=0,pad=8)
    fig.text(.055,.09,'实柱为综合通过数。虚线框超出的部分表示落点达标、物理检查未通过。')
    fig.text(.055,.043,'回退沿用已验原轨迹。多次相同轨迹不能当作独立成功率样本。',color='#4f6977')
    fig.savefig(root/'faults.png',dpi=145);plt.close(fig)
    for group,title1,title2,fname in [
        ('mesh','同一控制设置在不同网格和步长下的落点','左柱使用固定轨迹，右柱使用 10 ms 指定包修正。下放时长均为 180 ms。','resolution'),
        ('unseen','六种未调参组合的落点','每对共用外部扰动和源时间噪声。横轴依次给出 X 起点偏移与摩擦参数。','unseen')]:
        fig,ax=plt.subplots(figsize=(11,6.7))
        fig.subplots_adjust(left=.10,right=.97,bottom=.22,top=.72)
        title(fig,title1,title2)
        keys='FB' if group=='mesh' else 'AB'
        sub=[[r for r in records if r['family']==group and r['mode']==key] for key in keys]
        ticks=[r['n']+'×'+r['n']+'\n'+r['us']+' μs' if group=='mesh' else
               '+'+r['shift']+' mm\nμ='+r['mu'] for r in sub[0]]
        errorplot(ax,[[float(r['error_mm']) for r in series] for series in sub],ticks,
                  ['固定轨迹' if group=='mesh' else 'A · 旧观测','B · 等指定包'],[rust,teal])
        fig.text(.055,.062,'落点仅为一项判据。完整结果还要求双瓣夹持、释放、静置和几何检查通过。',color='#4f6977')
        fig.savefig(root/(fname+'.png'),dpi=145);plt.close(fig)


if __name__=='__main__':
    draw(Path(sys.argv[1]))
