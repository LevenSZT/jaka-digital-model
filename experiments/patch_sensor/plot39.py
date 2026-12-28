"""Render matched outcomes without dropping rejected runs."""
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def render(root):
    with (root/'all.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    arms = [('clean','latest'), ('mixed','latest'), ('mixed','median'),
            ('stress','latest'), ('stress','median')]
    seeds = list(range(38001,38021))
    data = {(r['profile'], r['filtering'], int(r['seed'])):r for r in rows}
    if len(rows) != 100 or len(data) != 100:
        raise ValueError('Expected 100 distinct trials')
    palette = {'Pass':'#007864','Stopped':'#982f47','Completed, failed checks':'#da7921'}
    fig, axes = plt.subplots(2, 1, figsize=(13,7), height_ratios=[1.25,1])
    grid, errors = axes
    for i, (channel, method) in enumerate(arms):
        trials = [data[channel,method,s] for s in seeds]
        passed = 0
        for j, r in enumerate(trials):
            ok = r['passed']=='True'
            passed += int(ok)
            label = 'Pass' if ok else 'Stopped' if not r['orange_deg'] else 'Completed, failed checks'
            grid.add_patch(plt.Rectangle((j-.47,i-.45),.94,.90,color=palette[label]))
            if not ok:
                grid.text(j,i,'X' if label=='Stopped' else '!',ha='center',va='center',color='white')
        grid.text(19.7,i,f'{passed}/20',va='center',weight='bold')
    grid.set(xlim=(-.6,21),ylim=(4.6,-.6),yticks=range(5),
             yticklabels=[f'{c} / {m}' for c,m in arms])
    grid.legend(handles=[Patch(color=c,label=k) for k,c in palette.items()],
                loc='lower left', bbox_to_anchor=(0,1.01),ncol=3,frameon=False)
    for k, method in enumerate(('latest','median')):
        xs,ys = [],[]
        for j,seed in enumerate(seeds):
            r = data['stress',method,seed]
            if r['orange_deg'] and r['green_deg']:
                xs.append(j + (k-.5)*.24)
                ys.append(max(abs(float(r[c+'_deg'])) for c in ('green','orange')))
        errors.scatter(xs,ys,color=['#55548c','#007864'][k],label='stress / '+method)
    errors.axhline(5, color='#982f47',ls='--',label='5 degree threshold')
    errors.set(xlim=(-.6,21),ylabel='Max absolute yaw (deg)',xlabel='Seed suffix (38001 to 38020)')
    errors.set_ylim(bottom=0)
    errors.legend(loc='lower left',bbox_to_anchor=(0,1),ncol=3,frameon=False)
    for ax in axes:
        ax.set_xticks(range(20),[f'{s%100:02d}' for s in seeds])
        ax.spines[['top','right','left']].set_visible(False)
    fig.suptitle('C7  /  Left-arm two-object simulation     |     Same 20 scenarios per policy',weight='bold')
    fig.text(.13,.015,'Stopped trials count as failures above. No final yaw is imputed below. Mixed / latest is the V39 supplement.')
    fig.tight_layout(rect=(.02,.05,1,.96))
    with (root/'paired.png').open('xb') as out:
        fig.savefig(out,format='png',dpi=125)
    plt.close(fig)


if __name__ == '__main__':
    render(Path(sys.argv[1]))
