import simulator,config as C,policies,csv,sys
from concurrent.futures import ProcessPoolExecutor
def trial(args):
 name,sc,seed,method,cap=args
 e=simulator.EdgeSimulator(*sc,hw=C.HW_8B if name=='S5' else C.HW_1B)
 e.cap=cap
 fn=policies.POLICIES[method]
 if method=="Random":
    import numpy as np
    rng=np.random.default_rng(88000+seed)
    fn=lambda env:list(rng.integers(0,env.S,len(env.view)))
 m,p,u=simulator.run(e,fn,seed)
 return [name,seed,method,cap,m,p,u,len(e.arrive),len(e.failed),e.peak,e.pauses,e.resumes,e.bytes_moved,len(e.over)]
if __name__=='__main__':
 extra='extra' in sys.argv
 cases=[(n,sc,seed,m,c) for n,sc in [('S5',C.S5_SCENARIO)]+list(C.SCENARIOS.items()) for m in (['RR','LL','SAS','JSQ-speed','Random','PGS-oracle'] if extra else ['PGS (ours)']) for c in ([False] if extra else [False,True]) for seed in C.EVAL_SEEDS if not extra or n=='S5']
 with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "6"))) as pool,open('extra.csv' if extra else 'final.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('scenario seed method capped mean p99 unfinished arrivals failed peak pauses resumes bytes exceeded_prediction'.split())
    for row in pool.map(trial,cases):w.writerow(row);f.flush()
