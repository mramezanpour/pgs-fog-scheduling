
import config as C, simulator as S,logged_policies as P,csv,gzip,collections
from concurrent.futures import ProcessPoolExecutor
def trial(arg):
 n,sc,seed=arg
 e=S.EdgeSimulator(*sc,hw=C.HW_8B if n in ['S5','Stress'] else C.HW_1B,servers=['3090']*4 if n=='Stress' else None)
 e.sumkv=collections.defaultdict(int);e.first_gate={};e.admitted={};e.hol=set();e.obs={};e.snap=[]
 e.reset(seed)
 if n=='Stress':e.M[:]=20000
 while not e.step(P.pgs(e)):pass
 assert not e.failed and (n=="Stress" or not e.pauses) and len(e.finish)==len(e.arrive),(n,seed,e.failed,e.pauses,len(e.finish),len(e.arrive))
 rows=[(n,seed,i,j,w,e.admitted[i]-e.arrive[i],int(i in e.hol),m,e.sumkv[i]/y,c,z,alt,e.first_gate[i]-e.arrive[i],e.admitted[i]-e.first_gate[i]) for i,(w,m,c,z,y,j,alt) in e.obs.items()]
 return rows,[(n,seed,*pair) for pair in e.snap],sum(e.finish[i]-e.arrive[i] for i in e.finish)/len(rows)
if __name__=='__main__':
 cases=[(n,sc,k) for n,sc in [('S5',C.S5_SCENARIO)]+list(C.SCENARIOS.items()) for k in C.EVAL_SEEDS]
 ref={(r['scenario'],int(r['seed'])):float(r['mean']) for r in csv.DictReader(open('reference.csv')) if r['capped']=='False'}
 with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "6"))) as pool,gzip.open('requests.csv.gz','wt',newline='',compresslevel=2) as f,gzip.open('snap.csv.gz','wt',newline='',compresslevel=2) as g:
    a,b=csv.writer(f),csv.writer(g)
    a.writerow('scenario seed id server wait_pred wait_true hol kv_pred kv_true com_pred com_true fifo busy_slots after_gate_slots'.split());b.writerow('scenario seed com_pred com_true'.split())
    for (n,sc,k),(rows,snap,mean) in zip(cases,pool.map(trial,cases)):
        assert abs(mean-ref[n,k])<1e-9
        a.writerows(rows);b.writerows(snap)
        print(n,k,len(rows),sum(r[5]>0 for r in rows),flush=True)
