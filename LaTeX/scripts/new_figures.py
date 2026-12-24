"""Render R7 Figs. 2, 3, S1 and S5 in Japanese and English.

The alignment example is available only in fresh analysis output.
Use --estimates-only for the three aggregate plots without the corpus.
"""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf

from figure_style import setup_japanese

BLACK = "#1c1d1f"
GRAY = "#d2d2d2"
ORANGE = "#d56416"

def setup():
    setup_japanese()
    matplotlib.rcParams.update({"pdf.fonttype": 42, "font.size": 8.4, "text.color":BLACK,
        "axes.edgecolor":BLACK, "axes.labelcolor":BLACK, "axes.linewidth":.9,
        "xtick.color":BLACK, "ytick.color":BLACK, "savefig.facecolor":"white"})


def figure(width,height):
    return plt.figure(figsize=(width/25.4, height/25.4))

def save(fig, path):
    fig.savefig(path,metadata={"CreationDate": None})
    plt.close(fig)

def forest(results, out, en):
    f = pd.read_csv(results/"vowel_slopes.csv")
    f = f.loc[(f.model=="peak")&(f.clusters=="type")]
    vowels = list("aiueo")
    fig = figure(83,63)
    ax = fig.add_axes([.11,.186,.861,.678])
    ax.spines[["top","right","left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x",lw=.55,color=GRAY)
    ax.axvline(0,c=BLACK,lw=.85,ls=(0,(2,2)),zorder=2)
    positions = np.arange(4,-1,-1)
    for i,(side,label) in enumerate(zip(("within","between"), groups(en))):
        z = f.loc[f.scope==side].set_index("vowel").loc[vowels]
        assert len(z)==5 and (z.types==92).all() and (z.recordings==3036).all()
        assert abs(z.pp_oct.sum())<1e-7
        color = ORANGE if i else BLACK
        ax.errorbar(z.pp_oct.to_numpy(),positions+(-.161 if i else .161),
                    xerr=np.vstack([z.pp_oct-z.lo,z.hi-z.pp_oct]),
                    color=color,fmt="s" if i else "o",mfc=color if i else "white",mec=color,
                    ms=4.2,mew=.92,lw=1.05,capsize=3.15,zorder=3,label=label)
    ax.set(yticks=positions,yticklabels=["/"+v+"/" for v in vowels],
           xticks=range(-15,21,5),xlim=(-15.65,20.65),ylim=(-.52,4.52))
    ax.tick_params(axis="y",length=0,pad=4,labelsize=8.7)
    ax.tick_params(axis="x",width=.9,length=3,pad=2.6,labelsize=8.1)
    ax.set_xlabel("Share difference per doubling of peak frequency (pp)" if en else
                  "ピーク周波数が2倍のときの構成比の差（ポイント）",fontsize=8.05,labelpad=4.7)
    if en:
        ax.xaxis.set_label_coords(.46,-.18)
    fig.legend(loc="upper center",bbox_to_anchor=(.50 if en else .541,1.01),ncol=2,frameon=False,
               fontsize=8.55,handlelength=1.35,handletextpad=.52,columnspacing=1.55)
    save(fig,out/"fig3.pdf")

def wave(results, wav_root, out, en):
    ex = json.loads((results/"alignment.json").read_text(encoding="utf8"))["illustration"]
    y,fs = sf.read(wav_root/(ex["sound_id"]+".wav"))
    assert y.ndim==1 and fs==48000 and ex["word"]=="ピッ"
    stop=ex["recording_ms"]
    assert abs(len(y)/fs*1000-stop)<.1
    t=np.arange(len(y))/fs*1000
    a,b=ex["active_ms"]
    fig=figure(165,53)
    ax=fig.add_axes([.167,.525,.804,.433])
    ax.set(xlim=(0,stop),ylim=(-1.08,1.08),yticks=[-1,0,1])
    ax.spines[["bottom","top","right"]].set_visible(False)
    ax.set_ylabel("Relative\namplitude" if en else "相対振幅",fontsize=8.6,labelpad=4)
    ax.axvspan(a,b,facecolor="#e9e9ea",zorder=-3)
    ax.vlines([a,b],-1.08,1.08,ls=(0,(3,2)),lw=.7,color=BLACK)
    for x in [100,200,300,400,500,560]:
        ax.axvline(x,color=GRAY,lw=.5,zorder=-2)
    ax.plot(t,y/np.max(np.abs(y)),lw=.34,c=BLACK,rasterized=True)
    ax.tick_params(axis="y",length=3,width=.8,labelsize=8.2)
    ax.set_xticks([])
    c=fig.add_axes([.167,.235,.804,.242])
    c.set(xlim=(0,stop),ylim=(0,1),yticks=[],xticks=[0,100,200,300,400,500,560])
    c.spines[["left","top","right"]].set_visible(False)
    for j,(u,v,token) in enumerate(ex["labels_ms"]):
        c.fill_between([u,v],.075,.99,color=("#e8e8e8" if j==0 else "#fbe6d7"),lw=0)
        c.hlines(.97,u,v,color=BLACK if j==0 else ORANGE,lw=1.2)
        interval = f"{u:.0f}–{v:.0f} ms"
        text = f"{token} ({interval})" if en else f"{token}（{interval}）"
        c.text((u+v)/2,.526,text,ha="center",va="center",fontsize=8.4)
    c.text(-.022,.526,"Automatic\nlabels" if en else "自動ラベル",transform=c.transAxes,ha="right",va="center",fontsize=8.4)
    c.tick_params(axis="x",labelsize=8.2,width=.8,length=3,pad=3)
    c.set_xlabel("Time from recording onset (ms)" if en else "録音開始からの時間（ms）",labelpad=4,fontsize=8.6)
    fig.savefig(out/"figS1.pdf",dpi=600,metadata={"CreationDate":None})
    plt.close(fig)


def groups(en):
    return ("Within source types", "Between source types") if en else ("音源種内", "音源種間")


def graph(ax, limits, ticks, y, labels, ylimits, fontsize=8.0):
    ax.spines[["top","right","left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", lw=.55, color=GRAY)
    ax.axvline(0, c=BLACK, lw=.85, ls=(0,(2,2)), zorder=2)
    ax.set(yticks=y, yticklabels=labels, xticks=ticks, xlim=limits, ylim=ylimits)
    ax.tick_params(axis="y", length=0, pad=5, labelsize=fontsize)
    ax.tick_params(axis="x", width=.9, length=3, pad=2.6, labelsize=8.0)


def point(ax, s, i, k, lab, y, offset):
    c = [BLACK,ORANGE][i]
    ax.errorbar(s[k].to_numpy(), y+(1-2*i)*offset,
                xerr=np.vstack([s[k]-s[k+'_lo'],s[k+'_hi']-s[k]]), color=c, fmt='s' if i else 'o',
                mfc=c if i else 'white', mec=c, ms=4.2, mew=.92, lw=1.05, capsize=2.2, zorder=3, label=lab)


def legend(fig, x, fontsize=8.35):
    fig.legend(loc="upper center", bbox_to_anchor=(x,1.018), ncol=2, frameon=False,
               fontsize=fontsize, handlelength=1.35, handletextpad=.52, columnspacing=1.5)


def duration(df, out, en):
    s = df[(df['sample']=='full') & (df.fit=='linear')].set_index('item').loc[['H1','H1_raw','H4']]
    fig = figure(83,56)
    ax = fig.add_axes([.415,.25,.56,.58] if en else [.315,.25,.66,.58])
    y = np.array([2.,1.,0.])
    labels = (['Word-final sokuon\nAdjusted', 'Word-final sokuon\nUnadjusted',
               'Lengthening expression\nOne onset'] if en else
              ['語末促音\n終端レベル調整', '語末促音\n調整なし', '長音表現\nオンセット1つ'])
    graph(ax, (-22.5,23.3), range(-20,21,10), y, labels, (-.49,2.49), 7.45 if en else 8.0)
    for i,(k,lab) in enumerate(zip(('W','B'),groups(en))):
        point(ax, s, i, k, lab, y, .164)
    legend(fig, .50 if en else .56)
    title = ('Rate difference per doubling of active duration (pp)' if en else
             '活動区間長が2倍のときの使用率の差（ポイント）')
    fig.text(.5,.04,title,ha='center',fontsize=8.05)
    save(fig, out/'fig2.pdf')


def sensitivity(df, out, en):
    fig = figure(132,83)
    ax = fig.add_axes([.30,.178,.68,.706] if en else [.273,.178,.707,.706])
    y = np.arange(6,-1,-1,dtype=float)
    labels = (['Main analysis', 'Quadratics + interaction\n(full sample)', '4,354 matched singletons',
               'Common range', 'Central 90% overlap', 'Central 80% overlap',
               'Within-type span ≥ 2-fold'] if en else
              ['主解析','二次項と交互作用\n（全標本）','非共有の4,354録音','共通範囲','中央90%の共通範囲',
               '中央80%の共通範囲','種内の幅が2倍以上'])
    graph(ax, (-17,21), range(-15,21,5), y, labels, (-.48,6.48))
    series = (['Word-final sokuon (adjusted)', 'Lengthening expression (one onset)'] if en else
              ['語末促音（終端レベル調整）','長音表現（オンセット1つ）'])
    for i,(item,lab) in enumerate(zip(('H1','H4'),series)):
        a = df[df.item==item].set_index(['sample','fit'])
        a = a.loc[[('full','linear'),('full','separate_quadratic')]+[
            (k,'linear') for k in ['restore','overlap','middle90','middle80','span']]]
        point(ax, a, i, 'D', lab, y, .153)
    legend(fig, .50 if en else .545)
    title = ('Within − between slopes (pp per doubling of active duration)' if en else
             '活動区間長2倍当たりの傾きの差（種内 − 種間，ポイント）')
    fig.text(.58,.023,title,ha='center',fontsize=8.4)
    save(fig, out/'figS5.pdf')


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--wav-root", type=Path)
    mode.add_argument("--estimates-only", action="store_true")
    args = p.parse_args()
    df = pd.read_csv(args.results/"duration_check.csv")
    setup()
    for en, out in [(False,args.out), (True,args.out/"en")]:
        out.mkdir(parents=True, exist_ok=True)
        duration(df, out, en)
        sensitivity(df, out, en)
        forest(args.results, out, en)
        if not args.estimates_only:
            wave(args.results, args.wav_root, out, en)
