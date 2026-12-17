from compare import *
src=open('policies.py').read().replace('c = own + ext','c = own')
ns={};exec(src,ns)
def one(x):
 n,k=x;e=env(n)
 return [n,k,'Own',*S.run(e,ns['pgs'],k),len(e.arrive)]
if __name__=='__main__':
 with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "4"))) as pool,open('own.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('scenario seed method mean p99 unfinished arrivals'.split())
    for r in pool.map(one,[(n,k) for n in cases for k in C.EVAL_SEEDS]):w.writerow(r);f.flush()
