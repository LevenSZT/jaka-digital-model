"""Offline diagnostic timeline. Do not move the nominal acceptance endpoint."""
import argparse
from pathlib import Path
import numpy as np
from fixed import arrays, read, dump
from stability import RestMonitor
from protocol import write_csv


def timeline(a,us,release,stop):
    ticks=5000//us
    if not 0<=release<stop<=len(a) or (stop-release)%ticks or (len(a)-stop)%ticks:
        raise ValueError('Unaligned trace')
    monitor=RestMonitor(us)
    samples=[]
    for end in range(release+ticks,len(a)+1,ticks):
        elapsed=(end-release)*us//1000
        ready=monitor.push(a[end-ticks:end],elapsed)
        if elapsed<100:
            continue
        recent=a[end-20*ticks:end]
        current=recent[-10*ticks:]
        span=float(np.ptp(current[:,3:6],axis=0).max())
        samples.append(dict(relative_ms=(end-stop)*us//1000,height_mm=a[end-1,5],
            span50_mm=span,span100_mm=float(np.ptp(recent[:,3:6],axis=0).max()),
            supported=bool(np.all(current[:,7]==1)),ready100=ready,
            rest50=bool(span<.2 and np.all(current[:,7]==1)),
            error_mm=float(np.linalg.norm(a[end-1,3:5]-[21,-32]))))
    return samples


def diagnostic(root):
    folder=root/'rest_extension'
    data=arrays(folder)[0]
    index=read(folder/'diagnostic.json')
    stop=index['verified_prefix_steps']
    release=stop-index['original_ms']*10
    samples=timeline(data,100,release,stop)
    zero=next(r for r in samples if r['relative_ms']==0)
    if zero['rest50'] or zero['ready100']!=index['stable_at_end'] or samples[-1]['ready100']!=index['stable_final']:
        raise ValueError('Rest history disagrees')
    changes=[r['relative_ms'] for last,r in zip(samples,samples[1:]) if last['ready100'] and not r['ready100']]
    additional=[r for r in samples if r['relative_ms']>=0 and r['ready100']]
    summary=dict(revocations_ms=changes,first_ready_after_endpoint_ms=additional[0]['relative_ms'] if additional else None,
        still_ready_at_end=samples[-1]['ready100'],original=zero)
    write_csv(root/'rest_timeline.csv',samples)
    dump(root/'rest_timeline.json',summary)
    print(summary)
    return samples


def plot(out,samples):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','SimHei','Noto Sans CJK SC'],
                         'axes.unicode_minus':False,'font.size':11})
    fig,ax=plt.subplots(figsize=(10,4.8))
    fig.subplots_adjust(top=.76,bottom=.16,left=.11,right=.96)
    fig.text(.035,.9,'薄片在原终点附近再次运动',weight='bold',size=18,color='#163449')
    fig.text(.035,.811,'9×9 网格   /   100 μs 步长   /   按 5 ms 时钟，仅使用该时刻之前的物理记录',color='#486274')
    data=[r for r in samples if r['relative_ms']>=-400]
    t=[r['relative_ms'] for r in data]
    ax.axvspan(0,500,color='#d9e6f0',alpha=.6)
    ax.axvline(0,color='#566c80',lw=1)
    ax.axhline(.2,color='#7b5242',ls='--',lw=1.2)
    for k,color,label in [('span100_mm','#196477','过去 100 ms'),('span50_mm','#b95331','过去 50 ms')]:
        ax.plot(t,[r[k] for r in data],color=color,lw=2,label=label)
    ax.legend(frameon=False,loc='upper right')
    ax.set(xlim=(-400,500),ylim=(-.012,None),xlabel='相对于原终点的时间 (ms)  ·  蓝色区域为额外观察',
           ylabel='三轴中最大的峰峰值 (mm)')
    ax.spines[['top','right']].set_visible(False)
    ax.text(-370,.21,'0.2 mm 阈值',color='#795342')
    fig.savefig(out/'rest.png',dpi=135)
    plt.close(fig)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    root=ap.parse_args().out
    plot(root,diagnostic(root))
