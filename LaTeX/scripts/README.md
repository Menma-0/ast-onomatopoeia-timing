# R7の図の再生成 / Reproducing the R7 figures

## 全図 / All figures

`analysis/README.md` に従って実行環境、注釈のZIP、波形を用意する。日本語フォント（ヒラギノ角ゴシック、Noto Sans CJK JPなど）も必要になる。以下のコマンドは `analysis` から実行し、未作成の出力先を指定する。

From the `analysis` directory, use the environment and corpus inputs described in `analysis/README.md`. Install a Japanese font such as Noto Sans CJK JP or Hiragino Sans. Choose a new output directory.

```bash
PLOTS=1 PYTHON=python bash run.sh /path/to/annotations.zip /path/to/drysrc /path/to/recalculated
```

本文3図と補足5図を言語別に保存する。下表の出力先は再計算先からの、原稿内の位置はR7のルートからの相対パス。再計算しても原稿中のPDFは変更されない。

Each language has three main figures and five supplementary figures. Running the analysis leaves the manuscript PDFs untouched.

| 言語 / Language | 再計算先 / Relative to the new output directory | 原稿内 / Relative to the R7 root |
| --- | --- | --- |
| 日本語 | `figures/` | `LaTeX/figures/` |
| English | `figures/en/` | `LaTeX/en/figures/` |

## 集計表からの作図 / Plots from aggregate results

図2・図3・図S5は付属の集計表だけで再生成できる。以下も `analysis` から実行する。

To render Figs. 2, 3 and S5 in both languages using only the bundled aggregate tables, run the following command from `analysis`.

```bash
python ../LaTeX/scripts/new_figures.py --results results --estimates-only --out /path/to/plots
```

| 図 / Figure | 作図スクリプト / Script | 入力 / Inputs |
| --- | --- | --- |
| 1 | `render_fig1_ja.py` | 波形、表記、音素列と録音別の特徴量 / Waveforms, spellings, phoneme codes and temporary `timing_sound_features.csv` |
| 2 | `new_figures.py` | `duration_check.csv` の主解析、終端レベル調整なし、オンセット1つの3行 / Rows H1, H1_raw and H4, full sample, linear model |
| 3 | `new_figures.py` | `vowel_slopes.csv` のピーク周波数モデル、音源種でクラスター化 / Peak frequency model, standard errors clustered by source type |
| S1 | `new_figures.py` | 波形と再計算した `alignment.json` の作図例 / Waveform and the illustration in freshly computed alignment results |
| S2–S4 | `render_estimates_ja.py` | `timing_reanalysis.json`, `leave_one_type_out.csv`, `submission_results.json` |
| S5 | `new_figures.py` | `duration_check.csv` の傾きの差（種内 − 種間） / Within-type minus between-type slopes under seven conditions |

日本語を含む短いラベルはPDFのパスとして出力する。英語版の図1と図S1でも例示した仮名を保持する。図S1の作図例は再計算時に読み出すため、配布用の集計表からは省いている。

Japanese labels are outlined in the PDFs. The English versions of Figs. 1 and S1 retain the original kana. The alignment example for Fig. S1 is recovered during the full run and is omitted from the distributed aggregate tables.

図S1では波形の線のみ600 dpiでラスタライズし，軸と文字はベクトルとして保持する。

In Fig. S1, only the waveform trace is rasterized at 600 dpi. The axes and labels remain vector graphics.
