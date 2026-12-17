import completion,sequential,csv,numpy as np
from compare import env,greedy,ProcessPoolExecutor
def run(job):
 name,k,s=job
 mod=completion if name=='completion' else sequential
 n='S5'
 w=np.load(('completion_weights' if name=='completion' else 'weights')+f'/{n}_{s}.npz')
 actor=[w[f'arr_{i}'] for i in range(4)]
 e=env(n);e.reset(k);Q=np.zeros(8) if name=='completion' else 0;diff=0
 while True:
    a=mod.act(e,Q,actor)[0] if e.view else []
    diff+=sum(i!=j for i,j in zip(a,greedy(e)))
    if e.step(a):break
    Q,_=mod.balance(e,Q)
 lat=[v-e.arrive[i] for i,v in e.finish.items()]
 r=next(r for r in csv.DictReader(open(name+'.csv')) if r['scenario']==n and int(r['seed'])==k and int(r['training_seed'])==s)
 assert abs(np.mean(lat)-float(r['mean']))<1e-10 and abs(np.percentile(lat,99)-float(r['p99']))<1e-10
 return name,k,s,len(lat),diff
if __name__=='__main__':
 with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "6"))) as pool,open('prior_check.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('method seed training_seed count differences'.split())
    for row in pool.map(run,[(m,k,s) for m in ('completion','sequential') for k in range(1000,1010) for s in (1,2,3)]):w.writerow(row);f.flush()
