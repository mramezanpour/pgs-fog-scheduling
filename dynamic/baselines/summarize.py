import pandas as pd, numpy as np
from scipy.stats import wilcoxon,t
from pathlib import Path
g=pd.read_csv('greedy.csv')
assert len(g)==150 and g.unfinished.sum()==0
def summary(name,folder):
 a=pd.read_csv(name+'.csv')
 assert len(a)==150 and not a.duplicated(['scenario','training_seed','seed']).any()
 assert (a.groupby(['scenario','seed']).arrivals.nunique()==1).all()
 for f in Path(folder).glob('*.npz'):
    x=np.load(f)
    assert all(np.isfinite(x[k]).all() for k in x.files)
 stats=a.groupby(['scenario','training_seed'])[['mean','p99','unfinished']].mean()
 stats.to_csv(name+'_training.csv')
 print(stats)
 b=a.groupby(['scenario','seed'],as_index=False).mean(numeric_only=True)
 b['method']=name
 return b
frames=[g,pd.read_csv('own.csv'),summary('sequential','weights')]
if Path('completion.csv').exists():frames.append(summary('completion','completion_weights'))
v=pd.concat(frames)
assert v.groupby(['scenario','seed']).arrivals.nunique().max()==1
res=[]
for n,s in v.groupby('scenario'):
 for m,a in s.groupby('method'):
    y=a.set_index('seed').sort_index()['mean']
    z=s[s.method=='PGS'].set_index('seed').sort_index()['mean']
    assert len(y)==10
    d=y-z
    res.append([n,m,y.mean(),a.p99.mean(),a.unfinished.mean(),100*d.mean()/y.mean(),d.mean(),t.ppf(.975,9)*d.std()/np.sqrt(10),wilcoxon(d).pvalue if m!='PGS' else np.nan])
r=pd.DataFrame(res,columns='scenario method mean p99 unfinished_per_run reduction_pct delta half_ci wilcoxon_p'.split())
r.to_csv('summary.csv',index=False);print(r.round(5).to_string(index=False))
