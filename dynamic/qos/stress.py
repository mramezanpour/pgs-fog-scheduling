from compare import methods,P,C
from worker import run
import csv
def extra(job):
 methods.update({'RR':P.round_robin,'Random':P.random_policy})
 return run(job)
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "3"))) as pool,open('stress.csv','w',newline='') as f:
    f.write(open('runs.csv').readline().strip()+'\n')
    csv.writer(f).writerows(pool.map(extra,[('S5',k,m) for k in C.EVAL_SEEDS for m in ('RR','Random')]))
