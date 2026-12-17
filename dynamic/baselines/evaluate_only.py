import sequential,completion,csv
from compare import cases,C,ProcessPoolExecutor
if __name__=='__main__':
 for mod in [sequential,completion]:
    with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "7"))) as pool,open(mod.__name__+'.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('scenario seed training_seed mean p99 unfinished arrivals'.split())
        for rows in pool.map(mod.evaluate,[(n,k) for n in cases for k in C.EVAL_SEEDS]):w.writerows(rows)
