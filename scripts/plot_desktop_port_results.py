"""Plot the outcome of each simulated trial, distinguishing failed planning and placement."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison",type=Path)
    args = parser.parse_args()
    report = json.loads(args.comparison.read_bytes())
    outcomes = {}
    for c in report["conditions"]:
        pair = outcomes.setdefault(c["pair"],{})
        for t in c["trials"]:
            key = (c["layout"],t["task"],t["yaw_deg"])
            if key in pair:
                raise ValueError(f"Duplicate trial: {key}")
            pair[key] = 0 if c["failures"] else 2 if t["passed"] else 1
    keys = list(next(iter(outcomes.values())))
    if not keys or any(set(group)!=set(keys) for group in outcomes.values()):
        raise ValueError("Candidates require identical trial sets")
    matrix = np.array([[group[k] for k in keys] for group in outcomes.values()])
    colors = ["#727680","#d77c30","#237866"]
    fig,ax = plt.subplots(figsize=(12,4.1),layout="constrained")
    ax.imshow(matrix,cmap=ListedColormap(colors),vmin=-.5,vmax=2.5,aspect="auto")
    ax.set_yticks(range(len(outcomes)),[s.replace("_"," ") for s in outcomes])
    ax.set_xticks(range(len(keys)),["Ring" if task=="ring" else f"Arc\n{yaw:+d}°" for _,task,yaw in keys])
    for j,(layout,_,_) in enumerate(keys):
        if j and layout==keys[j-1][0]:
            continue
        count = sum(key[0]==layout for key in keys)
        ax.text(j+(count-1)/2,1.03,layout.replace("_"," "),transform=ax.get_xaxis_transform(),
                ha="center",va="bottom")
        if j:
            ax.axvline(j-.5,color="white",linewidth=3)
    for i,j in np.ndindex(matrix.shape):
        ax.text(j,i,["G","F","P"][matrix[i,j]],ha="center",va="center",color="white",weight="bold")
    fig.suptitle("RCM pairs across simulated tabletop trials")
    fig.legend(handles=[Patch(color=c,label=s) for c,s in zip(colors,
        ["G  Geometric plan rejected","F  Physics trial failed","P  Passed"])],
        loc="outside lower center",ncol=3,frameon=False)
    fig.savefig(args.comparison.with_name("trial_matrix.png"),dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()
