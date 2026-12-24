"""Exploratory first-vowel analyses. Work from vowel rates per recording, never from replicated answers."""
import argparse,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
import re

p=argparse.ArgumentParser()
for key in ['analysis','cache','out']:
    p.add_argument('--'+key,required=True,type=Path)
p=p.parse_args()
sys.path.insert(0,str(p.analysis))
from extend_analysis import design,VOWELS
Y=list(VOWELS)
d=pd.read_csv(p.cache/'base.csv').merge(pd.read_csv(p.cache/'f0/f0.csv'),on='sound_id',validate='one_to_one')
assert len(d)==4352
workers=pd.read_csv(p.cache/'workers.csv',dtype={'worker_id':str}).dropna(subset=Y)
d['peak']=d.log_peak/np.log(2)
d['centroid']=d.log_centroid/np.log10(2)
d['period']=np.log2(d.f0_hz)
peak=d[d.reliable_peak]
period=d[d.eligible==1]
strict=d[d.strict==1]
detail=[];overall=[];src=[];influence=[]

def family(source):
    """Pool number variants and the two spellings of the bell series."""
    return re.sub(r'\d+$','',source).replace('c1/bells','c1/bell')


def breakdown(name,z,cols):
    """Within-type variation and sensitivity of the slope to each source family."""
    X=z[cols].to_numpy(); y=z[Y].to_numpy()
    a=z.groupby('source_type')
    dx=X-a[cols].transform('mean').to_numpy()
    dy=y-a[Y].transform('mean').to_numpy()
    w=1/a.sound_id.transform('size').to_numpy()
    fam=z.source_type.map(family).to_numpy()
    labels=z.source_type.to_numpy()
    total_ss=np.sum(w*dx[:,0]**2)
    for f in np.unique(fam):
        keep=fam!=f
        weight=np.sqrt(w[keep,None])
        coef=np.linalg.lstsq(dx[keep]*weight,dy[keep]*weight,rcond=None)[0]
        influence.append(dict(model=name,omitted=f,**dict(zip(Y,100*coef[0]))))
        for i in np.unique(labels[fam==f]):
            mask=labels==i
            sx=dx[mask,0]
            b=sx@dy[mask]/(sx@sx) if np.ptp(sx)>1e-7 else np.full(5,np.nan)
            src.append(dict(model=name,source_type=i,family=f,n=mask.sum(),
                            range_oct=np.ptp(sx),share_ss=np.mean(sx**2)/total_ss,
                            **dict(zip(Y,100*b))))


def cluster(inf,groups,k):
    n=len(inf)
    label,vals=pd.factorize(groups)
    m=len(vals)
    val=np.zeros((m,5))
    np.add.at(val,label,inf)
    return val.T@val*(m/(m-1))*((n-1)/(n-k))
def run(label,z,cols,both=True):
    z,x,w,sw,sb=design(z,cols,Y)
    n,k=x.shape
    t=z.source_type.nunique()
    y=z[Y].to_numpy()
    assert np.allclose(y.sum(1),1)
    bread=np.linalg.inv(x.T@(w[:,None]*x))
    b=bread@(x.T@(w[:,None]*y))
    breakdown(label,z,cols)
    for mode in ['type','type_listener'][:1+int(both)]:
        if mode=='type':
            xs,ws,ys,groups=x,w,y,z.source_type
        else:
            sub=z[['sound_id','source_type']].reset_index().merge(workers[['worker_id','sound_id',*Y]],on='sound_id')
            ii=sub['index'].to_numpy()
            xs=x[ii];ws=w[ii]/np.bincount(ii)[ii]
            ys=sub[Y].to_numpy();groups=sub.source_type
            np.testing.assert_allclose(b,bread@(xs.T@(ws[:,None]*ys)),atol=1e-9)
        e=ys-xs@b
        for side,wx,bx in [('within',1,0),('between',0,1),('within_minus_between',1,-1)]:
            c=np.zeros(k);c[1]=wx/sw[0];c[1+len(cols)]=bx/sb[0]
            theta=c@b
            scores=(ws*(xs@bread@c))[:,None]*e
            cov=cluster(scores,groups,k)
            if mode=='type_listener':
                cov+=cluster(scores,sub.worker_id,k)-cluster(scores,pd.MultiIndex.from_arrays([groups,sub.worker_id]),k)
            positive=np.linalg.eigvalsh(cov[:4,:4]).min()>1e-15
            f=theta[:4]@np.linalg.pinv(cov[:4,:4])@theta[:4]/4 if positive else np.nan
            sd=sw[0] if side=='within' else sb[0] if side=='between' else np.nan
            base=dict(model=label,clusters=mode,scope=side,recordings=n,types=t,sd_oct=sd)
            overall.append(dict(**base,F=f,p=stats.f.sf(f,4,t-1)))
            se=np.sqrt(np.maximum(0,np.diag(cov)))
            ci=se*stats.t.ppf(.975,t-1)
            pv=2*stats.t.sf(np.abs(theta/se),t-1)
            for j,v in enumerate(Y):
                detail.append(dict(**base,vowel=v,pp_SD=100*sd*theta[j],pp_oct=100*theta[j],lo=100*(theta-ci)[j],hi=100*(theta+ci)[j],p=pv[j],holm5=multipletests(pv,method='holm')[1][j]))
run('peak',peak,['peak'])
run('centroid',d,['centroid'])
run('period',period,['period'])
run('period_strict',strict,['period'],False)
run('period_no_bowl',period[period.source_type!='a2/bowl'],['period'],False)
run('period_n10',period[period.groupby('source_type').sound_id.transform('size')>=10],['period'],False)
run('centroid_same',peak,['centroid'])
run('peak_adjusted',peak,['peak','centroid','log_duration_30','log1p_onsets'])
run('peak_n10',peak[peak.groupby('source_type').sound_id.transform('size')>=10],['peak'])
r=pd.DataFrame(overall)
keep=r.model.isin(['peak','centroid','period']) & (r.clusters=='type') & (r.scope!='within_minus_between')
r.loc[keep,'holm6']=multipletests(r.loc[keep,'p'],method='holm')[1]
for file,data in [('joint',r),('slopes',detail),('sources',src),('influence',influence)]:
    pd.DataFrame(data).to_csv(p.out/('vowel_'+file+'.csv'),index=False)
print(r[(r.scope=='within')|keep].round(6).to_string(index=False))
