from pathlib import Path
import pandas as pd,numpy as np
root=Path(__file__).resolve().parent
a,b=[pd.read_csv(root/x) for x in ['artifact_runs.csv','paired.csv']]
assert len(a)==len(b)==102 and (a.inputs==b.inputs).all()
assert np.allclose(a[a.method=='PGS']['mean'],b[b.method=='PGS']['mean'])
d=pd.concat([a,b[b.method!='PGS']])
rows=[]
for name,g in d.groupby('scenario'):
 m=g.pivot(index='seed',columns='method',values='mean')
 p=g.pivot(index='seed',columns='method',values='p99')
 assert len(g)==3*len(m) and g.groupby('seed').inputs.nunique().max()==1
 rows.append([name,len(m),*m.mean(),*p.mean(),100*(1-m.PGS.mean()/m['Llumnix-AE'].mean()),sum(m.PGS<m['Llumnix-AE']),g.unfinished.sum(),g.fallback.sum()])
out=pd.DataFrame(rows,columns='case seeds AE main PGS AE99 main99 PGS99 reduction wins unfinished fallback'.split())
out.to_csv(root/'summary.csv',index=False)
print(out.round(4).to_string(index=False))
