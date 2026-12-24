"""Table S6. Recompute within-type WLS effects per octave and deletion checks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
VOWELS = list('aiueo')
PAD = 'c5/padlock'


def summaries(base):
    d = pd.read_csv(base)
    assert d.sound_id.is_unique and len(d) == 4352
    d = d.loc[d.reliable_peak].dropna(subset=['log_peak', *VOWELS]).copy()
    d['x'] = d.log_peak / np.log(2)
    np.testing.assert_allclose(d[VOWELS].sum(axis=1), 1)
    g = d.groupby('source_type')
    x = d.x - g.x.transform('mean')
    # Equal total weight per type. The centred regressor is orthogonal
    # to the intercept and type mean even within each cluster.
    products = d[VOWELS].sub(g[VOWELS].transform('mean')).mul(x, axis=0)
    products['xx'] = x**2
    s = products.groupby(d.source_type).mean()
    s['n'] = g.size()
    return s.loc[s.n >= 2]


def fit(s):
    # Exact within block of the three-column model and its CR1 sandwich.
    n, t, k = int(s.n.sum()), len(s), 3
    xx = s.xx.sum()
    xy = s[VOWELS].to_numpy()
    beta = xy.sum(axis=0) / xx
    score = (xy - s.xx.to_numpy()[:, None] * beta) / xx
    se = np.sqrt((score**2).sum(axis=0) * (t / (t - 1)) * ((n - 1) / (n - k)))
    p = 2 * stats.t.sf(abs(beta / se), t - 1)
    h = stats.t.ppf(.975, t - 1) * se
    return pd.DataFrame(dict(recordings=n, types=t, within_ss=xx,
                             pp_oct=100*beta, se=100*se, lo=100*(beta-h),
                             hi=100*(beta+h), p=p, holm5=multipletests(p, method='holm')[1]),
                        index=pd.Index(VOWELS, name='vowel'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', type=Path, help='local base.csv')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/vowel_check.csv')
    args = parser.parse_args()
    s = summaries(args.base)
    assert (s.n.sum(), len(s), s.at[PAD, 'n']) == (3036, 92, 3)
    omitted = {label: fit(s.drop(label)) for label in s.index}
    fits = {'peak': fit(s), 'peak_no_padlock': omitted[PAD], 'peak_n10': fit(s.loc[s.n >= 10])}
    ref = pd.read_csv(args.out.parent / 'vowel_slopes.csv')
    for name in ['peak', 'peak_n10']:
        rows = ref.query("model == @name and scope == 'within' and clusters == 'type'").set_index('vowel')
        cols = ['recordings', 'types', 'pp_oct', 'lo', 'hi', 'p', 'holm5']
        np.testing.assert_allclose(fits[name][cols], rows.loc[VOWELS, cols], atol=1e-10, rtol=1e-9)
    out = pd.concat(fits, names=['model'])
    out['lost_types'] = len(s) - out.types
    out['lost_recordings'] = s.n.sum() - out.recordings
    out['lost_recordings_pct'] = 100*out.lost_recordings / s.n.sum()
    out['lost_ss_pct'] = 100*(1 - out.within_ss / s.xx.sum())
    out['change_pp_oct'] = out.pp_oct - out.index.get_level_values('vowel').map(fits['peak'].pp_oct)
    out.to_csv(args.out)
    print(out.loc[(slice(None), ['i', 'o']), :].to_string())
    print('Padlock share of removed SS (%)', 100*s.at[PAD, 'xx']/s.loc[s.n < 10, 'xx'].sum())
    print('Types with nonzero within-SS at n >= 10', ((s.n >= 10) & (s.xx > 1e-14)).sum())
    loo=pd.concat(omitted,names=['excluded_type'])
    loo.to_csv(args.out.with_name('vowel_leave_one_out.csv'))
    for v in ['i', 'o']:
        slopes = pd.Series({label: a.at[v, 'pp_oct'] for label, a in omitted.items()})
        q = pd.Series({label: a.at[v, 'holm5'] for label, a in omitted.items()})
        delta = slopes - fits['peak'].at[v, 'pp_oct']
        print(v, 'padlock slope', 100*s.at[PAD, v]/s.at[PAD, 'xx'],
              'share of sequential change (%)', 100*delta[PAD]/(fits['peak_n10'].at[v, 'pp_oct']-fits['peak'].at[v, 'pp_oct']),
              'largest abs. shift dropping', delta.abs().idxmax(), 'range', slopes.min(), slopes.max(),
              'Holm5 < .05 count', (q < .05).sum(), 'other Holm5 range', q.drop(PAD).min(), q.drop(PAD).max())


if __name__ == '__main__':
    main()
