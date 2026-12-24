"""Local sensitivity calculations. Arguments: analysis directory, input base.csv, raw4354.csv, output directory."""
import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.sandwich_covariance import cov_cluster
from scipy.stats import t


def eligible(d):
    return d[d.groupby('source_type').sound_id.transform('size')>=2].copy()

def restriction(d,kind):
    g=d.source_type
    x=np.log2(d.duration_30)
    if kind=='span':
        return eligible(d[x.groupby(g).transform('max')-x.groupby(g).transform('min')>=1-1e-12]),np.nan,np.nan
    if kind in ['full','restore']:
        return d,np.nan,np.nan
    # Intersect absolute supports. Each type gets total weight one.
    # Central ranges use inverse CDF quantiles, calculated before restriction.
    m=x.groupby(g).mean()
    p={'overlap':0,'middle90':.05,'middle80':.10}[kind]
    def limits(x,w):
        j=np.argsort(x)
        cw=w[j].cumsum()
        return x[j[np.minimum(np.searchsorted(cw,cw[-1]*np.array([p,1-p])),len(cw)-1)]]
    a,b=limits(x.to_numpy(),1/x.groupby(g).transform('size').to_numpy())
    c,e=limits(m.to_numpy(),np.ones(len(m)))
    lo,hi=max(a,c),min(b,e)
    # Keep recordings and the original source means in the same interval.
    mask=x.between(lo,hi) & g.map(m).between(lo,hi)
    return eligible(d[mask]),2**lo,2**hi

def run(d,item,kind,quadratic=False):
    d=eligible(d[d['onsets_0.20']==1] if item=='H4' else d)
    d,lo,hi=restriction(d,kind)
    g=d.source_type
    G=g.nunique()
    def split(z):
        m=z.groupby(g).mean()
        return z-g.map(m),g.map(m)-m.mean()
    x=np.log2(d.duration_30)
    w,b=split(x)
    X=pd.DataFrame(dict(const=1.,W=w,B=b))
    if item=='H1':
        X['Tw'],X['Tb']=split(d.terminal_30)
    if quadratic:
        # Average derivatives over 1/n weighted observations for W and B.
        # Mean w and mean b equal 0. W^2 is demeaned within type.
        X['W2'],_=split(w*w)
        X['B2']=b*b
        X['WB']=w*b
    y=d['long' if item=='H4' else 'sokuon']*100.
    fit=sm.WLS(y,X,weights=1/x.groupby(g).transform('size')).fit()
    C=cov_cluster(fit,g,use_correction=True)[1:3,1:3]
    v=fit.params.to_numpy()[1:3]
    tcrit=t.ppf(.975,G-1)
    r=dict(item=item,sample=kind,fit='separate_quadratic' if quadratic else 'linear',
           lower_s=lo,upper_s=hi,n=len(d),groups=G)
    for key,L in zip(['W','B','D'],np.array([[1,0],[0,1],[1,-1]])):
        val=L@v
        delta=tcrit*np.sqrt(L@C@L)
        r.update({key:val,key+'_lo':val-delta,key+'_hi':val+delta})
    r.update(var_W=C[0,0],var_B=C[1,1],cov_WB=C[0,1])
    # Fieller confidence set for a signed W/B, including cluster covariance.
    # Only emit an interval if it is bounded.
    f=np.outer(v,v)-tcrit**2*C
    if f[1,1]>0:
        roots=np.sort(np.roots([f[1,1],-2*f[0,1],f[0,0]]))
        assert np.isrealobj(roots)
        r.update(ratio_pct=v[0]/v[1]*100,ratio_lo=roots[0]*100,ratio_hi=roots[1]*100)
        for root in roots:
            L=np.array([1,-root])
            np.testing.assert_allclose(abs(L@v),tcrit*np.sqrt(L@C@L),atol=1e-8)
    return r

if __name__=='__main__':
    OUT=Path(sys.argv[4])
    analysis,base,raw=map(Path,sys.argv[1:4])
    d=pd.read_csv(base)
    r=pd.read_csv(raw)
    assert len(d)==4352 and len(r)==4354 and r.is_primary.sum()==4352
    sub=r.loc[r.is_primary].set_index('sound_id').sort_index().drop(columns='is_primary')
    pd.testing.assert_frame_equal(sub,d.set_index('sound_id').sort_index()[sub.columns],
                                  check_dtype=False,atol=1e-10,rtol=1e-10)
    assert (r.loc[~r.is_primary,'onsets_0.20']>1).all()
    ref=json.loads((analysis/'base/duration_contrasts.json').read_text())
    rows=[]
    for item in ['H1','H1_raw','H4']:
        for k in ['full','restore','span','overlap','middle90','middle80']:
            for q in [False,True]:
                row=run(r if k=='restore' else d,item,k,q)
                if k=='full' and not q and item in ref:
                    for key,name in [('W','within'),('B','between'),('D','within_minus_between')]:
                        for suffix,prop in [('','estimate'),('_lo','low'),('_hi','high')]:
                            np.testing.assert_allclose(row[key+suffix],ref[item][name][prop],atol=1e-8)
                rows.append(row)
    a=pd.DataFrame(rows)
    ref2=pd.read_csv(analysis/'results/contrast_sensitivity.csv')
    for i,c in [('H1_raw','without_terminal'),('H1','span'),('H4','span')]:
        m=ref2[(ref2.item==i[:2])&(ref2.condition==c)].iloc[0]
        n=a[(a.item==i)&(a['sample']==('full' if i=='H1_raw' else 'span'))&(a.fit=='linear')].iloc[0]
        np.testing.assert_allclose([m.contrast,m.lo,m.hi],[n.D,n.D_lo,n.D_hi],atol=1e-8)
    a.to_csv(OUT/'duration_check.csv',index=False)
    print(a.loc[(a.fit=='linear')|a['sample'].isin(['full','middle90']),['item','sample','fit','lower_s','upper_s','n','groups','W','B','D','D_lo','D_hi','ratio_pct','ratio_lo','ratio_hi']].round(3).to_string(index=False))
