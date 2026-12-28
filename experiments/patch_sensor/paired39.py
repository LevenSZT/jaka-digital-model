"""Supplement the mixed channel with a matched latest-only control."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

from batch38 import one, save, specification


def protocol():
    plan = specification(38001, 20)
    plan.update(arms=[['mixed', 'latest']], reference='V38 mixed_median',
                primary='paired complete success; all stops fail',
                secondary='max absolute yaw and landing distance on common successes only',
                status='exploratory, same scenarios, not a holdout')
    return json.loads(json.dumps(plan))


def run_control(folder, workers):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'protocol.json'
    plan = protocol()
    if path.exists():
        if json.loads(path.read_text(encoding='utf8')) != plan:
            raise ValueError('Changed protocol')
    else:
        save(path, plan)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = []
        for case in plan['cases']:
            seed = case['seed']
            if not (folder / f'{seed}_mixed_latest.json').exists():
                jobs.append(pool.submit(one, folder, seed, 'mixed', 'latest'))
        for job in jobs:
            print(*job.result(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    run_control(args.folder, args.workers)
