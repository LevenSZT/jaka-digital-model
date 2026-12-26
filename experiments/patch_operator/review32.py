"""Pair sensor decisions with independently replayed and verified physical outcomes."""
import argparse
from pathlib import Path
from functools import partial
import numpy as np

from selector32 import (CASES, SEEDS, MOVES, validate, training, observe, predict, packets,
                        PRESETS, read, dump, arrays)
from boundary import candidate
from review30 import validate_trial, write_csv, independent

POLICIES = ('multi','threshold','band',*MOVES)


def summarize(rows):
    return {key:dict(passed=sum(int(row[key+'_ok']) for row in rows),
                     mean_mm=float(np.mean([row[key+'_mm'] for row in rows])),
                     worst_mm=max(row[key+'_mm'] for row in rows)) for key in POLICIES}


def leave_one_out(samples, sources):
    """Diagnostic only: the excluded condition cannot act as its own neighbor."""
    rows = []
    for sample in samples:
        name = sample['group']
        other = [s for s in samples if s['group'] != name]
        if len(other) != len(samples)-1:
            raise ValueError('Duplicate training group')
        parent, = [s/'trials'/name for s in sources if (s/'trials'/name).is_dir()]
        idx = read(parent/'index.json')
        history = arrays(parent/idx['base']['path'])[0][23550:23950]
        stream = packets(PRESETS['loss_P'])
        counts = {k:0 for k in MOVES}
        ok = 0
        for seed in SEEDS:
            key = observe(history, stream, seed, other)[1]['method']
            counts[key] += 1
            ok += idx[key]['passed']
        rows.append(dict(group=name,passed=ok,**counts))
    return rows


def score_case(group, base, records, observer, samples):
    history = base[0][23550:23950]
    stream = packets(PRESETS['loss_P'])
    rows = []
    for seed in SEEDS:
        prior, slip = independent(history,stream[7],seed)
        _, detail = observer(history,stream,seed)
        choices = dict(multi=detail['method'],threshold=prior,band=candidate(slip),
                       **{k:k for k in MOVES})
        row = dict(group=group,seed=seed,slip=slip)
        for k,v in choices.items():
            row[k] = v
            row[k+'_ok'] = records[v]['passed']
            row[k+'_mm'] = records[v]['error_mm']
        # Exploratory sensitivity only. Bias the force difference, not the contact solver.
        for key,bias in [('minus',-.003),('plus',.003)]:
            x = np.array(detail['features'])
            x[2] += bias
            branch,_ = predict(x,samples)
            row[key] = branch
            row[key+'_ok'] = records[branch]['passed']
        rows.append(row)
    first = rows[0]
    online, = [r for r in records.values() if r['online']]
    if online['method'] != first['multi']:
        raise ValueError('Mismatch with initial decision')
    return rows, dict(**first,mu=online['mu'],shift=online['shift'],
                      best_mm=min(r['error_mm'] for r in records.values() if r['passed']),
                      multi_passes=sum(r['multi_ok'] for r in rows),
                      changed=sum(r['multi']!=first['multi'] for r in rows))


def chart(root, groups):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
    fig,ax=plt.subplots(figsize=(11,5.5))
    x=np.arange(len(groups))
    for idx,(key,label,color) in enumerate([('threshold','原单阈值','#92a7b6'),
                                            ('fixed','固定补偿','#d08c35'),
                                            ('multi','多特征选择','#0a827c')]):
        ax.bar(x+(idx-1)*.24,[r[key+'_mm'] for r in groups],width=.23,label=label,color=color)
    ax.axhline(5,color='#ac3647',linestyle='--',lw=1.3,label='5 mm 验收线')
    ax.set_xticks(x,[r['group']+'\n'+r['multi'] for r in groups])
    ax.set_ylabel('落点误差 (mm)')
    ax.set_title('C7 柔性片放置  /  8 组新工况 · 种子 3201',loc='left',pad=18,fontsize=15)
    ax.legend(ncols=4,loc='upper right',frameon=False)
    ax.set_ylim(0,7.6)
    ax.spines[['top','right']].set_visible(False)
    ax.set_xlabel('下方标注多特征选择器实际采用的补偿轨迹')
    fig.tight_layout()
    fig.savefig(root/'comparison.png',dpi=155)
    plt.close(fig)


def review(root,sources):
    samples = validate(root)
    if samples != training(sources):
        raise ValueError('Changed calibration data')
    observer = partial(observe,samples=samples)
    trials, replay, groups = [], [], []
    for name,condition in CASES.items():
        parent = root/'trials'/name
        idx = read(parent/'index.json')
        base = arrays(parent/idx['base']['path'])
        records = {k:validate_trial(root,name,k,idx[k],base,condition=condition,
                                    seed=SEEDS[0],observer=observer) for k in MOVES}
        trials.extend(records.values())
        rows, group = score_case(name,base,records,observer,samples)
        groups.append(group)
        replay.extend(rows)
    summary = dict(groups=len(groups),passed=sum(r['multi_ok'] for r in groups),
                   physics=len(trials),replays=len(replay),first=summarize(groups),
                   sensor=summarize(replay),bias={k:sum(row[k+'_ok'] for row in replay)
                                                 for k in ('minus','plus')},
                   different=sum(g['changed'] for g in groups),
                   min_gap_mm=min(r['gap_mm'] for r in trials),
                   min_fixture_mm=min(r['fixture_mm'] for r in trials),
                   min_ratio=min(r['min_ratio'] for r in trials),
                   max_axis_mm=max(r['axis_mm'] for r in trials))
    for key,rows in [('groups',groups),('replay',replay),('physics',trials),
                     ('leave_one_out',leave_one_out(samples,sources))]:
        write_csv(root/(key+'.csv'),rows)
    dump(root/'summary.json',summary)
    print(summary,flush=True)
    chart(root,groups)


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--sources',nargs=2,type=Path,required=True)
    args=ap.parse_args()
    review(args.root,args.sources)
