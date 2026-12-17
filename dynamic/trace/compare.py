import csv, numpy as np,config as C,policies as P,simulator as S
from concurrent.futures import ProcessPoolExecutor
def greedy(e,ordered=False):
 work=np.maximum(e.clock-e.t,0)*e.vpre+np.array([sum(r[1] for r in q) for q in e.wait])
 out=[0]*len(e.view)
 idx=range(len(out))
 if ordered:idx=sorted(idx,key=lambda i:-sum(e.view[i][1:]))
 for k in idx:
    p=e.view[k][1];j=int(np.argmin((work+p)/e.vpre));out[k]=j;work[j]+=p
 return out
methods={'PGS':P.pgs,'PAG':greedy,'PAG-F':lambda e:greedy(e,True)}
cases={**C.SCENARIOS,'S5':C.S5_SCENARIO}
def env(n):return S.EdgeSimulator(*cases[n],hw=C.HW_8B if n=='S5' else C.HW_1B)
def test(x):
 n,k,m=x;e=env(n)
 return [n,k,m,*S.run(e,methods[m],k),len(e.arrive)]
if __name__=='__main__':
 with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "7"))) as pool,open('greedy.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('scenario seed method mean p99 unfinished arrivals'.split())
    for r in pool.map(test,[(n,k,m) for n in cases for k in C.EVAL_SEEDS for m in methods]):w.writerow(r);f.flush()
