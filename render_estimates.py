"""Render Figs. 2-4 using the model outputs, without distributing individual responses."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import t

BLACK, GRAY, ORANGE = "#1c1d1f", "#d2d2d2", "#d56416"
OUT = ["Word-final sokuon", "Lengthening expression"]
matplotlib.rcParams.update({"pdf.fonttype":42,"font.family":"DejaVu Sans","font.size":9,
    "text.color":BLACK,"axes.edgecolor":BLACK,"axes.labelcolor":BLACK,
    "axes.linewidth":1.15,"xtick.color":BLACK,"ytick.color":BLACK,"savefig.facecolor":"white"})

def frame(ax, vertical=True):
    ax.spines[["top","right"]].set_visible(False)
    if vertical:
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y",length=0)
    ax.tick_params(width=1.05,labelsize=9.8)
    ax.grid(axis="x" if vertical else "both",color=GRAY,lw=.65)
    ax.set_axisbelow(True)

def sensitivity(directory,timing,supp):
    fig = plt.figure(figsize=(5.12,3.22))
    ax = fig.add_axes([.25,.19,.732,.682])
    frame(ax)
    ax.axvline(0,color=BLACK,lw=1.1,ls=(0,(2,2)),zorder=2)
    scenarios = {r["scenario"]:r["models"] for r in timing["scenarios"]}
    for index,key in enumerate(("H1","H4")):
        base = scenarios["baseline"][key]["scale"]
        vals = []
        for name in ("baseline","trim_25dB","trim_35dB"):
            fit = scenarios[name][key]
            vals.append([fit[k]*100*np.log(2)/fit["scale"] for k in ("estimate","low","high")])
        fit = next(row for row in supp["fractional"] if row["hypothesis"]==key)
        vals.append([fit[k]*100*np.log(2)/base for k in ("average_partial_effect","ci95_low","ci95_high")])
        center,lo,hi=np.array(vals).T
        color=ORANGE if index else BLACK
        ax.errorbar(center,np.arange(3,-1,-1)+(.135 if not index else -.135),
                    xerr=[center-lo,hi-center],color=color,fmt="s" if index else "o",
                    mfc=color if index else "white",mec=color,ms=5.3,mew=1.05,lw=1.25,
                    capsize=3,zorder=4,label=OUT[index])
    ax.set(yticks=[3,2,1,0],yticklabels=["30 dB (baseline)","25 dB trim","35 dB trim","Fractional logit"],
           xticks=range(-10,16,5),xlim=(-10.8,16.5),ylim=(-.52,3.52))
    ax.set_xlabel("Slope per doubling of duration (percentage points)",fontsize=9.4)
    ax.tick_params(axis="y",labelsize=9.2)
    fig.legend(loc="upper center",bbox_to_anchor=(.56,1.005),ncol=2,frameon=False,
               fontsize=9.9,handlelength=1.5,handletextpad=.4,columnspacing=1.3)
    fig.savefig(directory/"fig2.pdf",metadata={"CreationDate":None})
    plt.close(fig)

def influence(directory,omissions,supp):
    fig,(main,delta)=plt.subplots(2,1,sharex=True,figsize=(5.1,4.54),
                                 gridspec_kw={"height_ratios":[3,1]})
    fig.subplots_adjust(left=.16,bottom=.135,right=.98,top=.98,hspace=.105)
    for a in (main,delta):
        frame(a,False)
        a.set_xlim(-3,105)
        a.set_xticks(range(0,101,20))
    main.set_ylim(-8.4,12.6)
    main.set_yticks(np.arange(-7.5,10.1,2.5))
    delta.set_ylim(-1.06,1.23)
    delta.set_yticks([-1,0,1])
    delta.axhline(0,c=BLACK,lw=1.2)
    main.set_ylabel("Difference per doubling (pp)",fontsize=10.5)
    delta.set_ylabel("Change from\nfull fit (pp)",fontsize=9.7)
    delta.set_xlabel("Number of sounds in omitted source type",fontsize=10.5)
    for n,h in enumerate(("H1","H4")):
        rows=omissions[omissions.hypothesis==h]
        slope=next(r for r in supp["planned"] if r["hypothesis"]==h)["doubling"]["estimate"]
        assert np.allclose(rows.pp_per_doubling-rows.change_pp,slope)
        main.axhline(slope,c=BLACK,lw=1.25)
        extreme=rows.loc[rows.change_pp.abs().idxmax()]
        for a,key in [(main,"pp_per_doubling"),(delta,"change_pp")]:
            a.scatter(rows.omitted_sounds,rows[key],s=16,facecolor="white",
                      edgecolor="#888888",linewidths=.85,zorder=3)
            a.scatter(extreme.omitted_sounds,extreme[key],s=40,facecolor=ORANGE,
                      edgecolor=BLACK,linewidths=1.05,zorder=4)
        main.text(99,11.65 if n else -7.65,OUT[n],va="center",ha="right",fontsize=10.5)
    fig.savefig(directory/"fig3.pdf",metadata={"CreationDate":None})
    plt.close(fig)

def forest(directory,supp):
    fig = plt.figure(figsize=(5.1,4.54))
    ax = fig.add_axes([.395,.14,.59,.745])
    frame(ax)
    ax.axvline(0,color=BLACK,lw=1.15,linestyle=(0,(2,2)),zorder=2)
    for i,r in enumerate(supp["planned"]):
        w=r["within"]
        sd=r["outcome_within_sd"]
        estimate=w["estimate"]/sd
        width=t.ppf(1-.05/(2*5),r["n_source_types"]-1)*w["se"]/sd
        y=4-i
        ax.hlines(y,estimate-width,estimate+width,color=GRAY,lw=8,zorder=3)
        timing=r["hypothesis"] in ("H1","H4")
        ax.errorbar(estimate,y,xerr=[[estimate-w["low"]/sd],[w["high"]/sd-estimate]],
                    color=BLACK,fmt="s" if timing else "o",mfc=ORANGE if timing else "white",
                    mec=BLACK,mew=1.15,ms=6,lw=1.25,capsize=3,zorder=5)
    labels=["Word-final sokuon\n× active duration","Word-final sokuon\n× terminal level",
            "Initial voiced obstruent\n× low-frequency ratio","Lengthening expression\n× active duration",
            "Mora count\n× onset count"]
    ax.set(yticks=list(range(4,-1,-1)),yticklabels=labels,ylim=(-.55,4.55),xlim=(-.34,.64))
    ax.tick_params(axis="y",labelsize=10,pad=6)
    ax.set_xlabel("Standardized within-type estimate",fontsize=10.1)
    fig.legend(handles=[Line2D([],[],color=GRAY,lw=7,label="Simultaneous CI"),
        Line2D([],[],color=BLACK,marker="o",mfc="white",label="95% CI"),
        Line2D([],[],color=BLACK,marker="s",mfc=ORANGE,ls="none",label="H1 and H4")],
        loc="upper center",bbox_to_anchor=(.55,1.0),ncol=3,frameon=False,fontsize=9.7,
        handlelength=1.2,handletextpad=.48,columnspacing=1.05)
    fig.savefig(directory/"fig4.pdf",metadata={"CreationDate":None})
    plt.close(fig)

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing",type=Path,required=True,help="Directory written by reanalyze_timing.py")
    parser.add_argument("--results",type=Path,required=True,help="submission_results.json")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    timing=json.loads((args.timing/"timing_reanalysis.json").read_text())
    results=json.loads(args.results.read_text())
    sensitivity(args.out,timing,results)
    influence(args.out,pd.read_csv(args.timing/"leave_one_type_out.csv"),results)
    forest(args.out,results)
