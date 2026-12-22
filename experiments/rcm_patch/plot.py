"""Plot centroid drift and contact loss using recorded simulation frames."""
from pathlib import Path
import sys,json
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

root=Path(sys.argv[1])
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','DejaVu Sans'],
                     'axes.unicode_minus':False,'axes.edgecolor':'#ced8df',
                     'axes.spines.top':False,'axes.spines.right':False,'font.size':10})
fig,(ax,b)=plt.subplots(1,2,figsize=(11,5.8),gridspec_kw={'width_ratios':[.93,1.35]})
fig.subplots_adjust(left=.08,right=.965,top=.76,bottom=.18,wspace=.26)
fig.text(.055,.91,'C7  |  下放轨迹与柔性片落点',fontsize=18,weight='bold',color='#133445')
fig.text(.055,.84,'左图跟踪薄片节点的平均位置。右图从下放开始计时，短竖线表示开始松开钳瓣。',color='#47667b')
for name,label,col in [('c20','基线','#476fa0'),('c81','调整后','#008774'),
                       ('half81','调整后 · 步长减半','#b67414'),('mu81','调整后 · 高摩擦','#bd4853')]:
    frames=json.loads((root/name/'frames.json').read_text())
    f=[r for r in frames if r['phase'] in ('lower','release','withdraw')]
    xyz=np.array([r['row'][3:6] for r in f])
    release=[r['phase'] for r in f].index('release')
    t=np.arange(1,len(f)+1)*5
    ax.plot(*xyz[:,:2].T,color=col,lw=1.7,alpha=.86)
    ax.scatter(*xyz[release-1,:2],facecolor='white',s=36,edgecolor=col,zorder=5)
    end=np.array(frames[-1]['row'][3:5])
    ax.scatter(*end,color=col,s=50,zorder=6)
    error=np.linalg.norm(xyz[:,:2]-[21,-32],axis=1)
    b.plot(t,error,label=label,color=col,lw=2)
    b.vlines(t[release-1],error[release-1]-.7,error[release-1]+.7,lw=2,color=col)
ax.scatter(21,-32,marker='*',color='#142635',s=170,zorder=5)
ax.text(21,-33.2,'目标',ha='center')
ax.set(xlim=(7,28),ylim=(-36,-16),xlabel='平台 X（mm）',ylabel='平台 Y（mm）',title='平面轨迹   /   空心为松开前，实心为终点')
ax.set_aspect('equal')
b.set(xlabel='下放开始后的时间（ms）',ylabel='距目标中心（mm）',title='同一目标下的水平偏差',xlim=(0,480),ylim=(0,None))
b.legend(frameon=False,ncol=2,loc='upper center',fontsize=9)
b.set_ylim(top=max(19,b.get_ylim()[1]+3))
for a in (ax,b):
    a.grid(color='#e8eef1');a.set_axisbelow(True)
fig.text(.065,.045,'高摩擦组下放时已失去双瓣夹持，不能按落点误差排入通过组。图中轨迹每 5 ms 取样。',color='#47667b')
fig.savefig(root/'drift.png',dpi=145)

