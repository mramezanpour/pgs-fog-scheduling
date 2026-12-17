from stats import *
import config as C, simulator as S, policies as P,pandas as pd
from concurrent.futures import ProcessPoolExecutor
def run(x):
 name,k=x
 e=S.EdgeSimulator(*C.SCENARIOS[name]) if name in C.SCENARIOS else S.EdgeSimulator(*C.S5_SCENARIO,hw=C.HW_8B) if name=='S5-memory' else S.EdgeSimulator(min(60,round(.7*sum(C.HW_1B['gpu'][i][1] for i in C.SERVERS)/name)),name,215,False)
 res=[]
 for fn in (P.random_policy,P.pgs):
    res.append(S.run(e,fn,k))
    if len(res)==1:arr=e.arrive.copy();lin=e.lin.copy();pred=e.pred.copy()
    else:assert arr==e.arrive and lin==e.lin and pred==e.pred
 return [name,k,*res[0],*res[1]]
if __name__=='__main__':
 with ProcessPoolExecutor(7) as pool:
    rows=list(pool.map(run,[(n,k) for n in [*C.SCENARIOS,'S5-memory',100,250,500,1000,1500,2000] for k in (C.EVAL_SEEDS if isinstance(n,str) else range(2000,2010))]))
 df=pd.DataFrame(rows,columns='case seed random p99 left pgs pgs99 leftpgs'.split());df.to_csv(results_path('random_pairs.csv'),index=False)
 for file in ['main_results','s5_results','prompt_sweep']:
    path=results_path(file+'.csv');a=pd.read_csv(path);col=a.columns[0]
    for n in a[col].unique():
        b=df[df.case==n];assert abs(a.loc[(a[col]==n)&(a.method=='PGS (ours)'),'mean_latency_s'].iloc[0]-b.pgs.mean())<1e-7
        r=summarize({'Random':b.iloc[:,2:5].values,'PGS (ours)':b.iloc[:,5:].values})[0]
        for key in r:
            if key in a:a.loc[(a[col]==n)&(a.method=='Random'),key]=r[key]
    a.to_csv(path,index=False)
