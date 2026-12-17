from pathlib import Path
import numpy as np
import pandas as pd
import ast
from scipy.stats import t
root=Path(__file__).resolve().parent
def read(name,n=None):
    d=pd.read_csv(root/name)
    assert n is None or len(d)==n,(name,len(d),n)
    return d
for f in root.glob('*/*.py'):ast.parse(f.read_text(encoding='utf-8-sig'))
assert len({p.read_bytes() for p in root.glob('*/simulator.py')})==1
g=read('baselines/greedy.csv',150)
pg=g.query("method=='PGS'").sort_values(['scenario','seed'])
assert g.unfinished.sum()==0 and (g.groupby('method').arrivals.sum()==347188).all()
d=read('dyn/final.csv',100).query('capped==False').sort_values(['scenario','seed'])
assert len(d)==50 and d.peak.max()<=1 and not d.unfinished.sum()
np.testing.assert_allclose(pg[['mean','p99']],d[['mean','p99']],rtol=0,atol=1e-9)
a=read('abl/runs.csv',210)
for r in a.query("method=='Full'").itertuples():
    q=pg[(pg.scenario==r.scenario)&(pg.seed==r.seed)].iloc[0]
    assert abs(q['mean']-r.mean)<1e-9 and abs(q.p99-r.p99)<1e-9
v='estimator_validation/'
gates=[]
for file,n in [('requests',347188),('stress',15000)]:
    x=read(v+file+'.csv.gz',n)
    assert (x.wait_true==x.busy_slots+x.after_gate_slots).all()
    for name,m in x.groupby('scenario'):
        busy=m.busy_slots>0
        later=m.after_gate_slots>0
        y=m[later]
        gates.append([name,len(m),int((busy|later).sum()),int((busy&~later).sum()),int((later&~busy).sum()),int((busy&later).sum()),m.busy_slots.sum(),m.after_gate_slots.sum(),(y.wait_pred-y.after_gate_slots).abs().mean(),(y.fifo-y.after_gate_slots).abs().mean()])
pd.DataFrame(gates,columns='case n delayed busy_only gate_only both busy_slots after_gate_slots wait_mae_after_gate fifo_mae_after_gate'.split()).to_csv(root/'gate_summary.csv',index=False)
read(v+'closed.csv',10)
c=read('marginal_cost/pairs.csv',8000)
assert c.delta.notna().all() and (c.groupby(['scenario','seed','slot','mode']).server.nunique()==8).all()
r=read('robustness/rollout.csv',23426)
assert len(r.groupby(['scenario','seed','slot']))==500 and not r.query('certified==1').flip.sum()
read('hw/summary.csv',25)
for file,n in [('results',240),('short',120),('proxy',15)]:read('hw/'+file+'.csv',n)
read('measured/sensitivity.csv',120)
frames=[g,read('baselines/own.csv',50)]
for name in ['sequential','completion']:
    x=read('baselines/'+name+'.csv',150)
    assert (x.groupby(['scenario','seed']).training_seed.nunique()==3).all() and not x.unfinished.sum()
    frames.append(x.groupby(['scenario','seed'],as_index=False)['mean'].mean().assign(method=name))
read('baselines/prior_check.csv',60)
rows=[]
for name,m in pd.concat(frames).groupby('scenario'):
    p=m.pivot(index='seed',columns='method',values='mean')
    assert p.shape==(10,6) and p.notna().all().all()
    for k in sorted(set(p)-{'PGS'}):
        delta=1000*(p[k]-p.PGS)
        h=t.ppf(.975,9)*delta.sem()
        rows.append([name,k,p.PGS.mean(),p[k].mean(),100*(1-p.PGS.mean()/p[k].mean()),(delta>0).sum(),delta.mean(),delta.mean()-h,delta.mean()+h])
pd.DataFrame(rows,columns='scenario method pgs_s other_s gain_pct wins delta_ms lower95_ms upper95_ms'.split()).to_csv(root/'paired_stats.csv',index=False)
trace=read('trace/results.csv',15)
assert (trace.completed==19366).all()
a,b=[read('dispatch/'+f+'.csv',102) for f in ['artifact_runs','paired']]
assert (a.inputs==b.inputs).all() and (a.groupby(['scenario','seed']).inputs.nunique()==1).all()
np.testing.assert_allclose(a[['mean','p99']],b[['mean','p99']],rtol=0,atol=1e-9)
np.testing.assert_allclose(a.query("scenario=='Azure' and method=='PGS'")[['mean','p99']],trace.query("ms==1000 and method=='PGS'")[['mean_s','p99_s']])
q=read('qos/runs.csv',153)
assert (q.groupby('method').arrivals.sum()==366554).all() and not q.unfinished.sum()
print('QoS stress misses:',read('qos/stress.csv',20).unfinished.sum())
print('PASS. See paired_stats.csv and gate_summary.csv')
