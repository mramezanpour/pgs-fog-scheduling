import pandas as pd,numpy as np,json,zipfile,glob
z=zipfile.ZipFile(glob.glob('PGS_3060*.zip')[0])
a=pd.read_csv(z.open('requests.csv'));g=pd.read_csv(z.open('groups.csv'))
assert len(a)==150 and len(g)==110 and (a.placement=='GPU').all() and (a.ctx_loaded==4096).all()
assert np.allclose(a.decode_s*1000/a.output_tokens,a.ms_per_decode_token)
assert not a.duplicated(['model','phase','words','limit','clients','rep','client']).any()
print('short outputs',sum(a.output_tokens<a.limit))
print(a.groupby(['model','phase','clients']).decode_tok_s.agg(['mean','median']))
print(g.groupby(['model','clients']).aggregate_tok_s.median())
v=a[(a.phase=='single') & a.model.str.startswith('llama')].copy()
m=v.input_tokens+(v.output_tokens-1)/2
y=v.ms_per_decode_token
s=32768/336e6
base=2470/336
v['m']=m;v['nominal']=base+s*m+3.9
v['residual']=y-base-s*m
for w in v.words.unique():
 t=v.words!=w
 v.loc[~t,'offset_cv']=base+s*m[~t]+v.residual[t].mean()
 v.loc[~t,'linear_cv']=np.polyval(np.polyfit(m[t],y[t],1),m[~t])
v.to_csv('predictions.csv',index=False)
print('slope,intercept',np.polyfit(m,y,1),'nominal slope',s)
print('mean measured nominal residual',y.mean(),v.nominal.mean(),v.residual.mean())
print('range',v.input_tokens.min(),v.input_tokens.max())
for k in ['nominal','offset_cv','linear_cv']:
 e=v[k]-y
 print(k,'bias MAE RMSE MAPE%',e.mean(),abs(e).mean(),np.sqrt((e*e).mean()),(abs(e)/y).mean()*100)
print(v.groupby('words')[['input_tokens','ms_per_decode_token','nominal','residual','offset_cv','linear_cv']].mean().to_string())
legacy=a[(a.phase=='legacy_prompt') & a.model.str.startswith('llama')]
for off in [3.9,v.residual.mean()]:
 diff=base+s*(legacy.input_tokens+(legacy.output_tokens-1)/2)+off-legacy.ms_per_decode_token
 print('legacy Llama offset, MAE, RMSE',off,abs(diff).mean(),np.sqrt((diff**2).mean()))
print('clock and temperature at group endpoints')
for model,group in g.groupby('model'):
 data=pd.DataFrame([json.loads(x) for key in ['before_json','after_json'] for x in group[key]])
 for k in ['temperature.gpu','clocks.sm','clocks.mem']:
    val=pd.to_numeric(data[k],errors='coerce')
    print(model,k,val.min(),val.max())
