import os,sys,csv
from pathlib import Path
if __name__=='__main__':
 os.chdir(Path(__file__).resolve().parent)
 sys.path.insert(0,os.getcwd())
 os.environ['OPENBLAS_NUM_THREADS']='1'
 from concurrent.futures import ProcessPoolExecutor
 from ab_worker import variants,test,C
 jobs=[(n,k,m) for n in ('S4-long-prompt','S5','S1-default') for k in C.EVAL_SEEDS for m in variants]
 with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "7"))) as pool,open('runs.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('scenario seed method mean p99 unfinished arrivals'.split())
    for i,r in enumerate(pool.map(test,jobs)):
        w.writerow(r);f.flush();print(i+1,len(jobs),flush=True)
 from check import report
 report()
