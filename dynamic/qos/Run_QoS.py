import os,sys,csv
from pathlib import Path
if __name__=='__main__':
 os.chdir(Path(__file__).resolve().parent)
 sys.path.insert(0,os.getcwd())
 os.environ['OPENBLAS_NUM_THREADS']='1'
 from run_trace import rows
 from worker import run
 from compare import cases,methods,C
 from concurrent.futures import ProcessPoolExecutor
 jobs=[(n,k,m) for n in ['Azure',*cases] for k in ([0] if n=='Azure' else C.EVAL_SEEDS) for m in methods]
 with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "6"))) as pool,open('runs.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('scenario seed method arrivals unfinished failed single ttft_s ttft99_s tpot_ms tpot99_ms strict main loose'.split())
    for i,r in enumerate(pool.map(run,jobs)):
        w.writerow(r);f.flush();print(i+1,len(jobs),r[:3],flush=True)
 from stress import extra
 with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "4"))) as pool,open('stress.csv','w',newline='') as f:
    f.write(open('runs.csv').readline().strip()+'\n')
    csv.writer(f).writerows(pool.map(extra,[('S5',k,m) for k in C.EVAL_SEEDS for m in ('RR','Random')]))
 from summarize import summarize
 summarize()
 print('Finished. See summary.csv')
