from replay import *
from scipy.stats import t
from collections import defaultdict
rows=list(csv.DictReader(open('pairs.csv')))
assert len(rows)==8000 and all(r['delta'] for r in rows)
for m in ['prefix','slot']:
 a=[r for r in rows if r['mode']==m]
 def arr(k):return np.array([float(r[k]) for r in a]).reshape(-1,8)
 z=arr('delta');ii=np.arange(len(z))
 def regret(k):return z[ii,arr(k).argmin(1)]-z.min(1)
 diff=regret('price')-regret('own')
 seeds=arr('seed')[:,0];x=np.array([diff[seeds==s].mean() for s in C.EVAL_SEEDS])
 print(m,'price minus own (s)',x.mean(),t.interval(.95,9,loc=x.mean(),scale=x.std(ddof=1)/np.sqrt(10)))
 print('altered scores',np.sum(abs(arr('fifo')-arr('price'))>1e-9),'wait>0',np.sum(arr('wait')>0))
 print('within 100ms',np.mean(regret('price')<=.1))
def full(e,b,assign):
 x=copy.deepcopy(e);x.reqs=b;x.t_slots=x.t+1;x.finish={}
 while not x.step(assign):assign=[]
 assert not x.failed
 return x.finish
for n,sc in [('S5',C.S5_SCENARIO)]+list(C.SCENARIOS.items()):
 data=[r for r in rows if r['scenario']==n and r['seed']=='1000'][:16]
 e=simulator.EdgeSimulator(*sc,hw=C.HW_8B if n=='S5' else C.HW_1B);e.reset(1000)
 while e.t<int(data[0]['slot']):e.step(policies.pgs(e))
 a=policies.pgs(e);idx=sorted(range(len(a)),key=lambda i:-sum(e.view[i][1:]))
 pos=int(data[0]['position']);k=idx[pos];rid=e.reqs[k][0]
 for mode in ['prefix','slot']:
    inds=sorted(idx[:pos] if mode=='prefix' else idx[:pos]+idx[pos+1:])
    lo=full(e,[e.reqs[i] for i in inds],[a[i] for i in inds])
    for r in data:
        if r['mode']!=mode:continue
        ids=sorted(inds+[k]);hi=full(e,[e.reqs[i] for i in ids],[a[i] if i!=k else int(r['server']) for i in ids])
        assert abs(hi[rid]-e.t+sum(hi[i]-v for i,v in lo.items())-float(r['delta']))<1e-8
 print(n,'16 fleet checks passed')
