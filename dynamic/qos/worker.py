import numpy as np,csv
from compare import env, methods,S
def run(job):
 n,k,m=job
 if n=='Azure':
    from run_trace import trial
    e=trial(1000,m)
    ref=next(r for r in csv.DictReader(open('reference.csv')) if r['ms']=='1000' and r['method']==m)
    target=[ref['mean_s'],ref['p99_s']]
 else:
    e=env(n)
    if m=='Random':
        rng=np.random.default_rng(k+40000)
        S.run(e,lambda state:list(rng.integers(0,state.S,len(state.view))),k)
    else:S.run(e,methods[m],k)
    if m in ("RR","Random"):ref=None
    else:
        ref=next(r for r in csv.DictReader(open('greedy.csv')) if (r['scenario'],int(r['seed']),r['method'])==job)
        target=[ref['mean'],ref['p99']]
 ids=list(e.finish);N=len(e.arrive)
 lat=np.array([e.finish[i]-e.arrive[i] for i in ids])
 if ref:assert np.allclose([lat.mean(),np.percentile(lat,99)],np.array(target,float),atol=1e-10,rtol=0)
 tt=np.array([e.first[i]-e.arrive[i] for i in ids])
 y=np.array([e.length[i] for i in ids])
 tp=1000*(lat-tt)/np.maximum(1,y-1)
 assert min(tt)>0 and min(tp)>=0 and np.allclose(tt+tp*(y-1)/1000,lat)
 def stats(x):return [np.mean(x),np.percentile(x,99)]
 return [n,k,m,N,N-len(ids),len(e.failed),sum(y==1),*stats(tt),*stats(tp[y>1]),*[100*np.sum((tt<=a)&(tp<=b))/N for a,b in [(0.5,10),(1,15),(2,20)]]]
