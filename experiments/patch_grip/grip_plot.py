"""Plot physical trials only. The offline action sweep is kept separate."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot(root,rows):
    plt.rcParams.update({'font.family':['Microsoft YaHei','DejaVu Sans'],
                         'axes.unicode_minus':False,'font.size':10})
    ink,teal,orange,red='#18344a','#007c79','#dd8541','#b84648'
    fig,(a,b)=plt.subplots(1,2,figsize=(12.5,5.2),gridspec_kw={'width_ratios':[.86,1.14]})
    fig.subplots_adjust(left=.07,right=.975,bottom=.23,top=.74,wspace=.22)
    fig.text(.04,.89,'柔性片放置实验   /   夹持保持与落点精度',color=ink,fontsize=19,weight='bold')
    fig.text(.04,.82,'左臂 CAD 钳瓣    ·    C7    ·    摩擦系数 0.85    ·    时间步 100 μs    ·    下放 180 ms',color=ink)
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7,colors=ink)
        ax.set_axisbelow(True)
    base=sorted([r for r in rows if r['profile']=='fixed' and r['duration_ms']==180
                 and r['us']==100 and r['angle']==.410 and r['mu']==.85],key=lambda r:r['mesh'])
    a.set_title('同轨迹下放  |  首次失去双瓣接触',loc='left',color=ink,pad=13)
    a.set_xlim(0,180)
    a.set_xticks([0,45,90,135,180])
    a.set_xlabel('下放时间 (ms)')
    a.set_yticks([2,1,0],['7×7','9×9','11×11'])
    a.grid(axis='x',color='#dae5ec')
    for i,r in enumerate(base):
        t=r['lower_loss_ms']
        a.barh(2-i,180,color='#eef3f6',height=.45)
        a.barh(2-i,t or 180,color=orange if t else teal,height=.45)
        a.text(t+5 if t else 90,2-i,f'{t:.1f} ms' if t else '保持至开钳',
               color=ink if t else 'white',va='center',ha='left' if t else 'center')
    b.set_title('7×7 网格  |  末态平面误差 (mm)',loc='left',color=ink,pad=13)
    for kind,offset,color,label in [('old',-.19,orange,'原策略'),('blend',.19,teal,'平滑策略')]:
        group=sorted([r for r in rows if r['arm']=='C7' and r['shift']==1.3
                      and r['profile'].startswith(kind+'-')],key=lambda r:r['lag_ms'])
        bars=b.bar(np.arange(len(group))+offset,[r['error_mm'] for r in group],.35,color=color,label=label)
        b.bar_label(bars,fmt='%.2f',padding=-17,fontsize=9,color='white',weight='bold')
    b.set_xticks(range(len(group)),[r['lag_ms'] for r in group])
    b.set_xlabel('模拟观测延迟 (ms)')
    b.set_ylim(0,10.5)
    b.axhline(5,color=red,ls='--',lw=1,label='5 mm 目标')
    b.legend(loc='upper left',ncol=3,frameon=False,fontsize=9)
    fig.text(.04,.058,'左图起点偏移 +1.1 mm。右图为 +1.3 mm，每档一对，0 ms 无噪声，其余各用不同种子，不能单独归因于延迟。',color=ink)
    fig.savefig(root/'comparison.png',dpi=145)
    plt.close(fig)

    group=[r for r in rows if r['transfer_x']==4 and r['transfer_y']==4]
    group.sort(key=lambda r:(r['shift']!=1.1 or r['us']!=100,-r['us'],r['arm']))
    ref=next(r for r in rows if r['profile']=='fixed_z+8')
    fig,ax=plt.subplots(figsize=(10,4.9))
    fig.subplots_adjust(left=.32,right=.95,top=.76,bottom=.23)
    fig.text(.04,.88,'9×9 柔性片   /   搬运预补偿的四项复核',fontsize=17,weight='bold',color=ink)
    fig.text(.04,.805,'闭合 0.418 rad    ·    高度参数 +8 mm    ·    目标固定    ·    横轴为落点误差 (mm)',color=ink)
    data=[ref]+group
    y=np.arange(len(data))
    ax.barh(y,[r['error_mm'] for r in data],height=.54,color=[teal if r['qualified'] else orange for r in data])
    for i,r in enumerate(data):
        ax.text(r['error_mm']+.08,i,f"{r['error_mm']:.3f}",va='center',color=ink,weight='bold')
    ax.set_yticks(y,[('原轨迹' if not i else '预补偿')+f"   {r['arm']}   +{r['shift']} mm   {r['us']} μs" for i,r in enumerate(data)])
    ax.invert_yaxis()
    ax.set_xlim(0,6.7)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=ink,length=0,pad=8)
    ax.axvline(5,color=red,ls='--',lw=1)
    ax.text(5.08,4,'5 mm 目标',va='center',color=red)
    fig.text(.04,.065,'仅在搬运轨迹叠加 (+4, +4) mm。表中偏移为起点 X，时间为物理步长。各工况均保持双瓣接触至开钳。',color=ink)
    fig.savefig(root/'placement.png',dpi=145)
    plt.close(fig)
