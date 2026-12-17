from concurrent.futures import ProcessPoolExecutor
import config as C,simulator as S,policies as P,csv
def run(args):
 n,k,m,eps=args
 C.OVERHEAD_S=eps/1000
 e=S.EdgeSimulator(*C.SCENARIOS[n])
 return [n,k,m,eps,*S.run(e,P.POLICIES[m],k),len(e.arrive)]
if __name__=='__main__':
 with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "7"))) as pool,open('sensitivity.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('scenario seed method offset mean p99 unfinished arrivals'.split())
    for r in pool.map(run,[(n,k,m,2.96537) for n in C.SCENARIOS for k in C.EVAL_SEEDS for m in ['PGS (ours)','SAS','JSQ-speed']]):w.writerow(r);f.flush()
