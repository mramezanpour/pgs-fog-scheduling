import csv,config as C,simulator as S,policies as P
from concurrent.futures import ProcessPoolExecutor
profiles={'base':(3.9,1,1),'low':(1,1,1),'high':(7.5,1,1),'bw':(3.9,.7,1),'slow':(3.9,1,.8),'fast':(3.9,1,1.2),'mixed':([7.5,3.9,1],1,1),'reverse':([1,3.9,7.5],1,1)}
class Env(S.EdgeSimulator):
 def reset(self,seed):
    super().reset(seed)
    self.t0+=self.off
 def tau(self,s,m):return super().tau(s,m)+self.off[s]
def run(arg):
 import numpy as np
 n,k,profile,method=arg
 eps,b,p=profiles[profile]
 e=Env(*(C.S5_SCENARIO if n=='S5' else C.SCENARIOS['S1-default' if n=='S1' else 'S4-long-prompt']),hw=C.HW_8B if n=='S5' else C.HW_1B)
 e.bw*=b
 eps=eps if isinstance(eps,list) else [eps]*3
 e.off=np.array([eps[['3080','3090','4090'].index(g)]/1000-C.OVERHEAD_S for g in e.servers])
 e.reset(k);e.vpre*=p
 while not e.step(P.POLICIES[method](e)):pass
 lat=[v-e.arrive[i] for i,v in e.finish.items()]
 return [n,k,profile,method,np.mean(lat),np.percentile(lat,99),len(e.arrive),len(e.arrive)-len(lat)]
if __name__=='__main__':
 with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "7"))) as pool,open('results.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('scenario seed profile method mean p99 arrivals unfinished'.split())
    for row in pool.map(run,[(n,k,p,m) for p in profiles for n in ['S5','S4'] for k in C.EVAL_SEEDS[:5] for m in ['PGS (ours)','SAS','JSQ-speed']]):w.writerow(row);f.flush()
