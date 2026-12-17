"""Render the data figures and a schematic of shortest-path supervision."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


DRAFT = Path(__file__).resolve().parent
FIGURES = DRAFT / "figures"
BAIGES = DRAFT.parent
BLUE = "#146C8C"
RED = "#A3444C"
INK = "#223144"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": INK,
    "axes.linewidth": 0.65,
    "xtick.color": INK,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def draw_revision():
    rows = read_csv(BAIGES / "interpretability/results/tables/contrasts.csv")
    fig, ax = plt.subplots(figsize=(3.3, 2.15), layout="constrained")
    edits = [
        ("numbers", "Number change", BLUE, "o"),
        ("paraphrase", "Same-answer rewording", RED, "s"),
    ]
    for kind, label, color, marker in edits:
        values = sorted(
            (r for r in rows if r["kind"] == kind and r["task"] == "math" and r["comparison"] == "reuse_minus_fresh" and r["clock"] == "restart"),
            key=lambda r: int(r["budget"]),
        )
        budget = [int(r["budget"]) for r in values]
        mean = [float(r["effect_pp"]) for r in values]
        low = [float(r["low_pp"]) for r in values]
        high = [float(r["high_pp"]) for r in values]
        ax.fill_between(budget, low, high, color=color, alpha=0.14, linewidth=0)
        ax.plot(budget, mean, color=color, marker=marker, markersize=3.8, linewidth=1.35)
        ax.annotate(
            label, xy=(budget[1], mean[1]), xytext=(7, 9 if kind == "numbers" else -12),
            textcoords="offset points", color=color, fontsize=7.5,
        )
    ax.axhline(0, color=INK, linewidth=0.7, linestyle=(0, (3, 3)), alpha=0.65)
    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 16, 32, 64], ["8", "16", "32", "64"])
    ax.minorticks_off()
    ax.set(xlabel="Additional passes", ylabel="Gain from reusing state (pp)", ylim=(-50, 45), xlim=(7.25, 72))
    fig.savefig(FIGURES / "revision_effect.pdf")
    plt.close(fig)


def draw_maze():
    rows = read_csv(BAIGES / "post_training/results/maze_test_5000.csv")
    fig, ax = plt.subplots(figsize=(3.3, 1.86), layout="constrained")
    for variant, label, color, marker, offset in [
        ("nearest", "Closest valid path", BLUE, "o", -0.10),
        ("semantic", "All valid paths", RED, "s", 0.10),
    ]:
        values = sorted(
            (r for r in rows if r["variant"] == variant),
            key=lambda r: int(r["nfe"]),
        )
        mean = [float(r["reference_delta_pp"]) for r in values]
        low = [m - float(r["reference_ci_low"]) for r, m in zip(values, mean)]
        high = [float(r["reference_ci_high"]) - m for r, m in zip(values, mean)]
        ax.errorbar(
            [i + offset for i in range(len(values))], mean, yerr=[low, high],
            label=label, color=color, fmt=marker, elinewidth=0.9, markersize=3.9, capsize=2.2,
        )
    ax.axhline(0, linewidth=0.7, color=INK, alpha=0.65, linestyle=(0, (3, 3)))
    ax.set_xticks([0, 1, 2], ["4", "16", "128"])
    ax.set(xlabel="Model passes", ylabel="Accuracy gain (pp)", xlim=(-0.42, 2.42), ylim=(-0.15, 3.75))
    ax.legend(loc="upper center", frameon=False, ncols=2, handletextpad=0.4, columnspacing=1.05)
    fig.savefig(FIGURES / "maze_objectives.pdf")
    plt.close(fig)


def tradeoffs():
    source = BAIGES.parent / "experiments_pablo/settled_wrong_detection/paper/figures/data.json"
    data = json.loads(source.read_text())["settled"]
    fig, axes = plt.subplots(1, 3, figsize=(6.7, 1.99), sharey=True)
    fig.subplots_adjust(left=.086, right=.978, bottom=.246, top=.756, wspace=.145)
    palette = [
        ("truncation", "Fixed pass", "#8272B1", ":", "^"),
        ("baseline_all", "Shared signal threshold", "#CE672B", "--", "s"),
        ("chain_risk", "Chain", "#007780", "-", "o"),
        ("oracle", "Oracle", "#213043", (0,(4,2,1,2)), None),
    ]
    with (DRAFT / 'original/retention.tex').open('w') as out:
        for ax, task, label, xmin, step in zip(axes, ["sudoku","maze","gsm8k"],["Sudoku","Maze","GSM8K"],[85,75,35],[5,5,15]):
            rules = data[task]['rules']
            for key, name, color, ls, marker in palette:
                r = rules[key]
                ax.plot(r['x'],r['y'],color=color,ls=ls,lw=1.55 if key=='chain_risk' else 1.05,label=name)
                if marker:
                    ax.scatter(r['saved'],r['kept'],s=15,marker=marker,color=color,edgecolors='white',linewidths=.35,zorder=5)
            ax.set(xlim=(xmin,100),ylim=(93,100.55),yticks=[94,96,98,100])
            ax.set_xticks(range(xmin,101,step) if task != "gsm8k" else [40,55,70,85,100])
            ax.tick_params(labelsize=7,length=2,pad=2)
            ax.set_title(label,fontsize=8.7,pad=4)
            print(r'\multicolumn{6}{@{}l}{\textbf{'+label+r'}}\\',file=out)
            for k,name in [('truncation','Fixed pass'),('baseline_all','Shared signal'),('baseline_setting','Per setting'),('or_rule','OR'),('cases_risk','Three classes'),('chain_risk','Chain'),('oracle','Oracle')]:
                r=rules[k]
                vals = [f'{s:.1f} / {y:.2f}' for s,y in zip(r['saved'],r['kept'])]
                a,b=r['area_95']
                v=f"{r['area']:.1f}"+rf"\,\ci{{{a:.1f}}}{{{b:.1f}}}"
                print(' & '.join([name]+vals+[v])+r'\\',file=out)
            print(r'\bottomrule' if task=='gsm8k' else r'\midrule',file=out)
    axes[0].set_ylabel('Accuracy retained (%)',fontsize=7.5)
    fig.text(.531,.046,'Model calls saved (%)',ha='center',fontsize=8)
    h,l=axes[0].get_legend_handles_labels()
    idx=[2,1,0,3]
    fig.legend([h[i] for i in idx],[l[i] for i in idx],loc='upper center',frameon=False,ncol=4,fontsize=8,borderaxespad=0,handletextpad=.5)
    fig.savefig(FIGURES / 'tradeoffs.pdf')
    plt.close(fig)


def draw_maps():
    import numpy as np
    data = read_csv(BAIGES / 'interpretability/data/geometry_full_width/spatial_summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(3.27,1.60))
    fig.subplots_adjust(left=.13,right=.83,bottom=.19,top=.86,wspace=.10)
    for ax,task in zip(axes,['sudoku','maze']):
        z=np.full((17,17),np.nan)
        for r in data:
            if (r['task'],r['point'],r['metric'],r['split'])==(task,'block_04','vector_fluctuation','all'):
                y,x=int(r['dr']),int(r['dc'])
                if (x or y) and max(abs(x),abs(y))<=8:
                    z[y+8,x+8]=float(r['mean'])
        assert np.isfinite(z).sum()>240
        im=ax.imshow(z,vmin=-.075,vmax=.30,cmap='Blues',interpolation='none',extent=[-8.5,8.5,8.5,-8.5])
        ax.set(xticks=[-8,0,8],yticks=[-8,0,8] if task=='sudoku' else [])
        ax.set_title(task.capitalize(),fontsize=8,pad=3)
        ax.tick_params(labelsize=6.4,pad=1,length=1.5)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel('Row offset',fontsize=7,labelpad=1)
    fig.text(.48,.012,'Column offset',ha='center',fontsize=7)
    c=fig.colorbar(im,cax=fig.add_axes([.862,.205,.028,.64]),ticks=[0,.15,.30])
    c.ax.tick_params(labelsize=6.3,length=1.5,pad=1)
    c.outline.set_visible(False)
    fig.savefig(FIGURES / 'maps.pdf')
    plt.close(fig)


def paths():
    from matplotlib.patches import Rectangle
    fig,axes=plt.subplots(1,3,figsize=(3.28,1.18))
    fig.subplots_adjust(left=.005,right=.995,top=.83,bottom=.188,wspace=.10)
    for ax,k,title,subtitle in zip(axes,[0,1,2],['Draft','Annotation','Closest path'],['One gap','13 edits','1 edit']):
        ax.set(xlim=(-.5,6.5),ylim=(-.5,4.5),aspect='equal')
        ax.axis('off')
        path_y=4 if k==1 else 0
        col=[BLUE,'#CA6534','#008071'][k]
        for x in range(7):
            for y in range(5):
                wall=(2<=x<=4 and 1<=y<=3) or (x in [0,6] and y!=2)
                marked=(x in (1,5) and min(2,path_y)<=y<=max(2,path_y)) or (y==path_y and 1<=x<=5)
                if not k and (x,y)==(3,0):
                    marked=False
                fill=col if marked else '#26384A' if wall else '#E1EBF1'
                ax.add_patch(Rectangle((x-.48,y-.48),.96,.96,color=fill,lw=0))
        for x,t in [(0,'S'),(6,'G')]:
            ax.text(x,2,t,ha='center',va='center',fontsize=7)
        ax.set_title(title,fontsize=7.9,pad=3)
        ax.text(3,-.93,subtitle,ha='center',va='top',color=col,fontsize=7.4)
    fig.savefig(FIGURES / 'paths.pdf')
    plt.close(fig)


def schedules():
    import re
    import numpy as np
    source = (BAIGES.parent / 'SCHEDULE_ABLATIONS_RESULTS.md').read_text()
    fig, axes = plt.subplots(1, 3, figsize=(6.65,1.64),sharey=True)
    fig.subplots_adjust(left=.106,right=.99,bottom=.19,top=.81,wspace=.065)
    labels = ['Lab','Linear','Log','Constant t=1','Constant t=0']
    for ax,title in zip(axes,['Sudoku-Hard','Maze-Hard','GSM8K']):
        block=source.split('### '+title,1)[1].strip().split('\n\n')[0]
        rows={line.split('|')[1].strip():re.findall(r'\(([\d.]+)%\)',line) for line in block.splitlines() if line.startswith('|')}
        values=np.array([rows[label] for label in labels],dtype=float)
        assert values.shape==(5,7)
        ax.imshow(values,cmap='GnBu',vmin=0,vmax=109,aspect='auto')
        for i,j in np.ndindex(values.shape):
            v=values[i,j]
            ax.text(j,i,f'{v:.1f}',color='white' if v>76 else INK,ha='center',va='center',fontsize=6.2)
        ax.set_xticks(range(7),['2','1','0','4→0','3→0','2→0','1→0'])
        ax.set_yticks(range(5),['Lab','Linear','Log','$t=1$','$t=0$'])
        ax.tick_params(labelsize=6.8,length=0,pad=2.4)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(title,fontsize=8.2,pad=4)
    fig.savefig(FIGURES / 'schedules.pdf')
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    draw_revision()
    draw_maze()
    tradeoffs()
    draw_maps()
    paths()
    schedules()
