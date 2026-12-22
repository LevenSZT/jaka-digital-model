"""Scientific comparison of complete trials to the stage 16 reference trajectories."""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

def plot(root,prior):
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
        'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
        'font.size':10,'axes.edgecolor':'#cee0ea','text.color':'#153446'})
    fig,axes=plt.subplots(2,2,figsize=(11.8,7.6),gridspec_kw={'width_ratios':[1.55,1]})
    fig.subplots_adjust(left=.075,right=.97,top=.83,bottom=.135,hspace=.54,wspace=.17)
    fig.text(.055,.93,'固定目标下的放置误差    |    μ = 0.85',weight='bold',size=18)
    fig.text(.055,.88,'横线和虚线圆为 5 mm 试验阈值。右图以目标中心为原点，显示开钳补偿后的实际落点。')
    def load(path):
        obj=json.loads((path/'result.json').read_text())
        if not obj['passed'] or not json.loads((path/'audit.json').read_text())['passed']:
            raise ValueError(path)
        return obj

    for i,(bar,scatter) in enumerate(axes):
        x=np.arange(6)
        before,after,positions=[],[],[]
        for arm in ['C7','R7']:
            for us,offset in ([(100,0),(50,0),(25,0)] if not i else [(100,-1.5),(100,0),(100,1.5)]):
                prefix=f'{arm}_{us}_0.85_'
                if not i:
                    before.append(load(prior/(prefix+'0.410_old'))['final_offset_mm'])
                obj=load(root/(prefix+f'{offset:+.1f}_arc'))
                after.append(obj['final_offset_mm'])
                positions.append(np.array(obj['end_mm'][:2])-[21,-32])
        if not i:
            for shift,label,color,values in [(-.18,'第 16 阶段','#8aa5ba',before),(.18,'开钳补偿','#007c74',after)]:
                rect=bar.bar(x+shift,values,width=.34,color=color,label=label)
                bar.bar_label(rect,padding=2,fmt='%.2f',fontsize=9)
            bar.legend(frameon=False,ncol=2,loc='upper right')
        else:
            rect=bar.bar(x,after,width=.56,color=['#007c74' if v<=5 else '#c85b2c' for v in after])
            bar.bar_label(rect,padding=2,fmt='%.2f',fontsize=10)
        bar.axhline(5,ls='--',lw=1,color='#aa4b18')
        bar.set_xticks(x,[f'{a} / {v}' for a in ['C7','R7'] for v in (['−1.5','0','+1.5'] if i else [100,50,25])])
        bar.set_ylim(0,10.6 if not i else 8)
        bar.set_title(['原始起点   ·   RCM 配置 / 步长 (µs)','起点偏移   ·   RCM 配置 / X 偏移 (mm)    |    步长 100 µs'][i],loc='left',weight='bold')
        bar.set_ylabel('中心误差 (mm)')
        scatter.add_patch(plt.Circle((0,0),5,ec='#aa4b18',ls='--',fc='#fff9ee'))
        scatter.plot(0,0,'+',color='#aa4b18',ms=12)
        for j,(arm,shape,col) in enumerate([('C7','o','#007c74'),('R7','s','#4256ae')]):
            dots=np.array(positions[j*3:j*3+3])
            scatter.scatter(*dots.T,marker=shape,s=60 if j==0 else 95,facecolors=col if not j else 'none',
                            edgecolors=col,label=arm,zorder=4)
        d=max(6,np.ceil(np.abs(positions).max())+1)
        scatter.set(xlim=(-d,d),ylim=(-d,d),aspect='equal',ylabel='ΔY (mm)',xlabel='ΔX (mm)')
        scatter.grid(color='#dde5eb',alpha=.6)
        scatter.legend(loc='upper left',bbox_to_anchor=(1.02,1),frameon=False)
    fig.text(.06,.035,'两图共用原始起点 100 µs 的两条记录。重叠符号表示落点接近。C7、R7 均由左臂执行，右臂停驻。')
    fig.savefig(root/'placement.png',dpi=145)
if __name__=='__main__':
    plot(Path(sys.argv[1]),Path(sys.argv[2]))
