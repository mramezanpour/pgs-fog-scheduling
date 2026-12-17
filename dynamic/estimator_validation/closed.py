from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import simulator,config as C,csv
s=Path('policies.py').read_text()
s='from fifo import forecast\n'+s.replace('    idx = range(len(reqs))','    prior=[[] for _ in range(S)]\n    idx = range(len(reqs))').replace('                    mean_rem = (np.mean(d["rem"]) if d["rem"] else r[2]) * tau_j','                    wait = forecast(env,j,r,prior)').replace('                    wait = excess / (max(d["com"], 1.0) / max(mean_rem, 1e-3))','').replace('        if rollout:', '        prior[j].append(r)\n        if rollout:')
ns={};exec(s,ns)
def test(seed):
 e=simulator.EdgeSimulator(*C.S5_SCENARIO,hw=C.HW_8B)
 return [seed,*simulator.run(e,ns['pgs'],seed),e.pauses]
if __name__=='__main__':
 with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "5"))) as pool, open('closed.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['seed','mean','p99','unfinished','pauses']);w.writerows(pool.map(test,C.EVAL_SEEDS))
