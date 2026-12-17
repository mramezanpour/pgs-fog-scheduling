import numpy as np,csv,copy,config as C,simulator as S,policies as P
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
src=Path('policies.py').read_text().replace('    for k in idx:', '    for k in env.perm:').replace('            c = own + ext','            c = own + ext\n            env.scores[k,j]=c;env.waits[k,j]=wait;env.coms[k,j]=d["com"]').replace('j = best[1]; out[k] = j','j = best[1] if env.force is None else env.force[k]; out[k] = j')
ns={};exec(src,ns)
def replay(env,v,perm,force=None):
 e=copy.copy(env);e.view=v;e.perm=perm;e.force=force
 e.scores,e.waits,e.coms=np.zeros((3,len(v),e.S))
 a=ns['pgs'](e)
 return np.array(a),e.scores,e.waits,np.maximum(e.coms,1)
def order(v):return sorted(range(len(v)),key=lambda k:-sum(v[k][1:]))
def audit(e,n,seed):
 v=e.view;t=e.reqs;p=order(v);q=order(t)
 a,c,_,_=replay(e,v,p)
 assert list(a)==P.pgs(e)
 b,_,_,_=replay(e,v,q)
 y,d,w,_=replay(e,t,q)
 lo=[(i,l,min(r,t[k][2])) for k,(i,l,r) in enumerate(v)]
 hi=[(i,l,max(r,t[k][2])) for k,(i,l,r) in enumerate(v)]
 _,L,wl,fl=replay(e,lo,q,y)
 _,U,wu,fu=replay(e,hi,q,y)
 L=L-wl+wl*fl/fu;U=U-wu+wu*fu/fl
 assert np.all(d>=L-1e-8) and np.all(d<=U+1e-8)
 alive=True;out=[]
 for h,k in enumerate(q):
    j=y[k]
    if alive and p[h]==k:
        assert np.all(c[k]>=L[k]-1e-8) and np.all(c[k]<=U[k]+1e-8)
    sep=all(sum(lo[k][1:])>sum(hi[r][1:]) for r in q[h+1:])
    gap=min(np.delete(L[k],j))-U[k,j]
    alive=alive and sep and gap>1e-9
    if alive:assert p[h]==k and a[k]==j
    out.append([n,seed,e.t,len(v),h,p.index(k),v[k][0],int(a[k]!=y[k]),int(e.servers[a[k]]!=e.servers[y[k]]),int(a[k]!=b[k]),int(b[k]!=y[k]),int(np.any(wu[k]>0)),int(alive),int(sep),gap])
 return out
def run(arg):
 n,sc,k=arg;e=S.EdgeSimulator(*sc,hw=C.HW_8B if n=='S5' else C.HW_1B);e.reset(k);out=[]
 slots=set(np.random.default_rng(48000+k).choice(np.arange(10,150),10,replace=False))
 while e.t<150:
    if e.t in slots and e.view:out.extend(audit(e,n,k))
    e.step(P.pgs(e))
 return out
if __name__=='__main__':
 with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "7"))) as pool,open('rollout.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('scenario seed slot size rank noisy_rank id flip type_change order_only fixed_order pressure certified separated gap'.split())
    for rows in pool.map(run,[(n,s,k) for n,s in [('S5',C.S5_SCENARIO)]+list(C.SCENARIOS.items()) for k in C.EVAL_SEEDS]):w.writerows(rows);f.flush()
