"""Causal rest monitor and contact events on the recorded physics clock."""
import numpy as np


class RestMonitor:
    """Each push consumes exactly 5 ms, requiring two complete 50 ms windows."""
    def __init__(self,us):
        if us not in (25,50,100):
            raise ValueError(us)
        self.count=5000//us
        self.blocks=[]
        self.ready=False
        self.revocations=0
        self.first=None
        self.since=None

    def push(self,block,end_ms):
        if len(block)!=self.count or not np.isfinite(block).all():
            raise ValueError('Bad physics block')
        supported=np.all((block[:,7]==1)&(block[:,0]==0))
        xyz=block[:,3:6]
        self.blocks.append((supported,xyz.min(axis=0),xyz.max(axis=0)))
        self.blocks=self.blocks[-20:]
        lo=np.min([b[1] for b in self.blocks],axis=0)
        hi=np.max([b[2] for b in self.blocks],axis=0)
        passed=len(self.blocks)==20 and all(b[0] for b in self.blocks) and max(hi-lo)<.2
        if passed and not self.ready:
            self.since=end_ms
            if self.first is None:
                self.first=end_ms
        if self.ready and not passed:
            self.since=None
            self.revocations+=1
        self.ready=bool(passed)
        return self.ready


def events(r,rows):
    us=round(r['dt']*1e6)
    start=30000//us
    stop=r['steps']-r['release_index']
    a=rows[start:]
    n=5000//us
    if len(a)!=stop+(500000//us if r['extended'] else 0) or len(a)%n:
        raise ValueError('Unexpected trace duration')
    last=a[stop-10*n:stop]
    span=np.ptp(last[:,3:6],axis=0)
    if bool(np.all(last[:,7]==1) and span.max()<.2)!=r['checks']['resting']:
        raise ValueError('Original rest gate changed')
    monitor=RestMonitor(us)
    for end in range(n,len(a)+1,n):
        monitor.push(a[end-n:end],end*us//1000)
        if end==stop:
            at_end=monitor.ready
    touching=a[:stop,0]>0
    released=np.flatnonzero(~touching)
    retouch=np.flatnonzero((~touching[:-1]) & touching[1:])+1
    # The patch often touches the plate *during lowering*. Time is relative
    # to the start of opening. Do not label an already-supported sample impact.
    land=np.flatnonzero(rows[:start+stop,7]==1)
    first=int(land[0]) if land.size and land[0]>0 else None
    impact=None
    if first is not None and first>=1000//us:
        dt=1000//us
        xyz=rows[first-dt:first+1,3:6]
        impact=float((xyz[0,2]-xyz[-1,2])*1000)
    def ms(i):
        return (int(i)+1)*us/1000
    return dict(first_loss_ms=r['phase']['release']['first_loss_ms'],
                first_free_ms=ms(released[0]) if released.size else None,
                retouches=len(retouch),first_retouch_ms=ms(retouch[0]) if retouch.size else None,
                plate_ms=ms(first-start) if first is not None else None,down_mm_s=impact,
                span50_mm=float(span.max()),first_stable_ms=monitor.first,
                stable_since_ms=monitor.since,revoked=monitor.revocations,
                stable_at_end=at_end,stable_final=monitor.ready,
                extra_ms=None if monitor.since is None else max(0,monitor.since-stop*us//1000),
                original_ms=stop*us//1000)
