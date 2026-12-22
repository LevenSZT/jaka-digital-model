"""Validate CAD/URDF alignment and both robot chains against the recorded motion."""
import sys
from pathlib import Path
import json
import numpy as np
from placement import audit,verify,TARGET

def check(out):
    read=lambda name: json.loads((out/name).read_text(encoding='utf8'))
    result=read('result.json')
    frames=read('frames.json')
    xyz=np.array([f['xyz'] for f in frames])
    initial=xyz[0,:,:2].mean(0)
    expected=np.array([21+result['pickup_shift_mm'],0])
    end=xyz[-1,:,:2].mean(0)
    if not np.allclose(initial,expected,atol=.01,rtol=0):
        raise ValueError(f'Unexpected starting position {initial}')
    if not np.array_equal(TARGET,result['target_mm']):
        raise ValueError('Target changed')
    error=np.linalg.norm(end-TARGET)
    if abs(error-result['final_offset_mm'])>1.e-4:
        raise ValueError('Wrong placement error')
    hinge=max(verify(out))
    geo=audit(out)
    geo.update(max_hinge_mm=hinge,measured_start_mm=initial.tolist(),measured_end_mm=end.tolist())
    (out/'audit.json').write_text(json.dumps(geo,indent=2,allow_nan=False))
    return geo

if __name__=='__main__':
    for key in sys.argv[2:]:
        check(Path(sys.argv[1])/key)
