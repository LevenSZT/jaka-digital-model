"""Warm single-process timings. Run when batch workers are idle. Not a hardware benchmark."""
import sys
from time import perf_counter_ns
from pathlib import Path
from protocol import read, dump, matrix, write_csv
from run_timing import arrays, determine, feedback, trajectory, FIXED
from source_motion import folder
def locate(root,c):
    base=folder(root,c)
    idx=read(base/'index.json')
    return idx,base/idx['folder']
from packets import window
import numpy as np


def measure(root,count=25):
    c=matrix()['center_B']
    idx,d=locate(root,c)
    e=determine(c)[1]
    a,q,ctrl,h=arrays(d)
    history=window(a[:24000],24000,100,e)
    rows=[]
    for i in range(count+1):
        t0=perf_counter_ns()
        xy,meta=feedback(history,c,e)
        t1=perf_counter_ns()
        p=trajectory('C7',1.1,.418,180,FIXED,8,(4,4),
                     lower_x=xy[0],lower_y=xy[1],lower_wait_ms=10)
        t2=perf_counter_ns()
        np.testing.assert_array_equal(q,p[0])
        np.testing.assert_array_equal(ctrl,p[3])
        np.testing.assert_array_equal(h,p[4])
        rows.append(dict(trial=i,feedback_ms=(t1-t0)/1e6,plan_ms=(t2-t1)/1e6,
                         total_ms=(t2-t0)/1e6))
    write_csv(root/'benchmark.csv',rows)
    result={}
    for key in ['feedback_ms','plan_ms','total_ms']:
        a=np.array([row[key] for row in rows[1:]])
        result[key]=dict(warm=count,first_ms=rows[0][key],median_ms=np.median(a),
                         p95_ms=np.percentile(a,95),max_ms=a.max(),over5=int(sum(a>5)),over10=int(sum(a>10)))
    dump(root/'benchmark.json',result)
    print(result)


if __name__=='__main__':
    measure(Path(sys.argv[1]))
