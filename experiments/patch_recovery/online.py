"""Two precomputed trajectories; decision uses only the delivered seq 7 observation."""
from pathlib import Path
from time import perf_counter_ns
import argparse
from recovery import BASE, SECOND, PRESETS, POLL, END, STEP, SEQ, choose, received
from trials import validate_design
from live import check_standby, run
from incremental import original
from bench29 import verify


class Recovery:
    def prepare(self, model):
        self.bank = {'base': (BASE, model.base),
                     'strong': check_standby(model, (SECOND, original(model.shift, 20, SECOND)))}

    def pick(self, history, stream, seed):
        start = perf_counter_ns()
        method, slip = choose(history, stream, seed)
        cmd, plan = self.bank[method]
        elapsed = (perf_counter_ns()-start+999)//1000
        if elapsed > END-POLL:
            raise ValueError('Backup selection missed its deadline')
        return cmd, plan, dict(seq=SEQ, arrival_us=received(stream)['arrival'], stamp_us=-STEP,
                               poll_us=POLL, selection_us=elapsed, method=method, slip_mm_s=slip)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root', type=Path)
    ap.add_argument('key', choices=[k for k,c in PRESETS.items() if c['lag']>=10])
    args = ap.parse_args()
    root = args.root.resolve()
    validate_design(root)
    verify(root)
    run(root, root, PRESETS[args.key], {}, recovery=Recovery())
