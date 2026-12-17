import csv,glob,numpy as np
from scipy.stats import t
a=[]
for f in ['results.csv','proxy.csv','short.csv']:a.extend(csv.DictReader(open(f)))
assert len(a)==375
with open('summary.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('scenario profile pgs sas jsq better reduction_pct paired_delta_s ci_half_width p99pgs unfinished'.split())
 for n in ('S1','S4','S5'):
    for p in dict.fromkeys(r['profile'] for r in a if r['scenario']==n):
        b=[r for r in a if r['scenario']==n and r['profile']==p]
        assert len(b)==15 and all(len(set(r['arrivals'] for r in b if r['seed']==str(k)))==1 for k in range(1000,1005))
        v=np.array([float(r['mean']) for r in b]).reshape(5,3)
        m=v.mean(0);j=1+m[1:].argmin();d=v[:,j]-v[:,0]
        row=[n,p,*m,['PGS','SAS','JSQ'][j],100*d.mean()/m[j],d.mean(),t.ppf(.975,4)*d.std(ddof=1)/np.sqrt(5),np.mean([float(r['p99']) for r in b[::3]]),sum(int(r['unfinished']) for r in b)]
        w.writerow(row);print(*[round(x,3) if isinstance(x,float) else x for x in row])
with open('residual.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['clock_setting','per_request_tok_s','time_ms','residual_ms'])
 for r in csv.DictReader(open(glob.glob('calibration/*.csv')[0])):
    if r['concurrency']=='1':
        v=float(r['per_request_tok_s']);w.writerow([r['clock_lock_MHz'],v,1000/v,1000/v-1930/336])
