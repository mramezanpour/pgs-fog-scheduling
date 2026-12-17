import numpy as np,copy,csv,policies,simulator,config as C
from fifo import forecast
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
src=Path('policies.py').read_text()
src=src.replace('    idx = range(len(reqs))','    prior=[[] for _ in range(S)]\n    idx = range(len(reqs))').replace('            c = own + ext','''            c = own + ext
            if k==env.target:
                alt=c-wait+forecast(env,j,r,prior) if wait>0 else c
                env.costs.append((c,alt,own,wait))''').replace('        if rollout:', '        prior[j].append(r)\n        if rollout:')
ns={'forecast':forecast};exec(src,ns)
def drain(e,j,batch):
    # Isolate the only server affected. Read-only request attributes are shared.
    x=copy.copy(e);x.S=1;x.t_slots=e.t+1;x.finish={};x.over=set();x.failed=set()
    for key in ['clock','bw','M','vpre','t0']:setattr(x,key,getattr(e,key)[[j]])
    for key in ['wait','active','held','pending','jobs']:setattr(x,key,[copy.deepcopy(getattr(e,key)[j])])
    x.first={};x.length={};x.batches=[];x.reqs=batch
    while not x.step([0]*len(x.reqs)):pass
    if x.failed or any(x.active+x.wait+x.held):return None
    return x.finish
def run(args):
    n,sc,seed=args
    e=simulator.EdgeSimulator(*sc,hw=C.HW_8B if n=='S5' else C.HW_1B);e.reset(seed)
    rng=np.random.default_rng(seed+48000)
    slots=set(rng.choice(np.arange(10,150),10,replace=False));rows=[]
    while e.t<150:
        a=policies.pgs(e)
        if e.t in slots and a:
            idx=sorted(range(len(a)),key=lambda i:-sum(e.view[i][1:]))
            pos=int(rng.integers(len(a)));k=idx[pos];rid=e.reqs[k][0]
            e.target=k;e.costs=[]
            assert ns['pgs'](e)==a and len(e.costs)==8
            for mode,others in [('prefix',idx[:pos]),('slot',idx[:pos]+idx[pos+1:])]:
                for j in range(8):
                    b=[e.reqs[i] for i in sorted(others) if a[i]==j]
                    lo=drain(e,j,b);hi=drain(e,j,sorted(b+[e.reqs[k]]))
                    own=delta=None
                    if lo is not None and hi is not None:
                        assert set(hi)==set(lo)|{rid}
                        own=hi[rid]-e.t
                        delta=own+sum(hi[i]-v for i,v in lo.items())
                    rows.append((n,seed,e.t,pos,len(a),rid,mode,j,a[k],*e.costs[j],own,delta))
        e.step(a)
    return rows
if __name__=='__main__':
 cases=[(n,sc,k) for n,sc in [('S5',C.S5_SCENARIO)]+list(C.SCENARIOS.items()) for k in C.EVAL_SEEDS]
 with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "7"))) as pool,open('pairs.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('scenario seed slot position batch id mode server chosen price fifo own wait realized_own delta'.split())
    for rows in pool.map(run,cases):
        w.writerows(rows);f.flush()
