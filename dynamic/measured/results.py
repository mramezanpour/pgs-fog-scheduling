import pandas as pd
s=pd.read_csv('sensitivity.csv')
assert len(s)==120 and s.groupby(['scenario','seed']).arrivals.nunique().max()==1
t=s.groupby(['scenario','method'])[['mean','p99','unfinished']].mean().unstack()
a=t['mean'].copy()
a['reduction_pct']=100*(1-a['PGS (ours)']/a[['JSQ-speed','SAS']].min(axis=1))
print(a.to_string(),s.unfinished.sum())
a.to_csv('summary.csv')
