import numpy as np,csv,collections
from scipy.stats import rankdata
g=collections.defaultdict(list)
for r in csv.DictReader(open('pairs.csv')):
 g[r['scenario'],r['mode'],r['seed'],r['slot']].append(r)
def corr(x,y):
 a=x-x.mean(1,keepdims=True);b=y-y.mean(1,keepdims=True)
 return np.divide((a*b).sum(1),np.sqrt((a*a).sum(1)*(b*b).sum(1)),out=np.full(len(x),np.nan),where=(a*a).sum(1)*(b*b).sum(1)>0)
with open('metrics.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('scenario mode rule sampled valid rank_n rho pearson_pooled mae rmse bias top1 regret median p95 changed own_mae external_mae'.split())
 for mode in ['prefix','slot']:
  for n in sorted(set(k[0] for k in g)) + ['ALL']:
   groups=[a for (name,m,_,_),a in g.items() if (name==n or n=='ALL') and m==mode]
   assert all([int(r['server']) for r in a]==list(range(8)) for a in groups)
   v=[a for a in groups if all(r['delta'] for r in a)]
   def arr(k):return np.array([[float(r[k]) for r in a] for a in v])
   y=arr('delta');p=arr('price');i=np.arange(len(y))
   assert np.all(p.argmin(1)==arr('chosen')[:,0])
   for rule in ['price','fifo','own']:
    x=arr(rule);z=x.argmin(1);d=x-y;reg=y[i,z]-y.min(1)
    rho=corr(rankdata(x,axis=1),rankdata(y,axis=1))
    own=arr('own')-arr('realized_own')
    row=[n,mode,rule,len(groups),len(v),np.isfinite(rho).sum(),np.nanmean(rho),np.corrcoef(x.flatten(),y.flatten())[0,1],abs(d).mean(),np.sqrt((d*d).mean()),d.mean(),(reg<=1e-9).mean(),reg.mean(),np.median(reg),np.percentile(reg,95),sum(z!=p.argmin(1)),abs(own).mean(),abs(d-own).mean()]
    w.writerow(row)
