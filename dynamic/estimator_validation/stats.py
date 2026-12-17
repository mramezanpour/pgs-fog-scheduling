import numpy as np,csv,gzip,collections
def load(names):
    out=collections.defaultdict(list)
    for name in names:
        path=name+'.csv.gz'
        count=skipped=0
        with gzip.open(path,'rt',newline='',encoding='utf-8-sig') as f:
            rd=csv.reader(f,strict=True)
            header=next((row for row in rd if row),None)
            width=4 if name.endswith('snap') else 14
            if not header or len(header)!=width or header[0]!='scenario':
                raise ValueError(f'{path}: invalid header {header}')
            for row in rd:
                if not row or (len(row)==1 and not row[0].strip()):
                    skipped+=1
                    continue
                if len(row)!=width or not row[0].strip():
                    raise ValueError(f'{path} line {rd.line_num}: expected {width} columns, got {len(row)}')
                try:
                    out[row[0]].append(list(map(float,row[1:])))
                except ValueError as err:
                    raise ValueError(f'{path} line {rd.line_num}: invalid numeric data') from err
                count+=1
        expected={'requests':347188,'stress':15000}.get(name)
        if not count or (expected and count!=expected):
            raise ValueError(f'{path}: unexpected record count {count}')
        print(path,'records',count,'blank lines ignored',skipped)
    return {k:np.array(v) for k,v in out.items()}
s=load(['snap','stress_snap'])
a=load(['requests','stress'])
with open('metrics.csv','w',newline='') as file:
 w=csv.writer(file)
 def show(*v):w.writerow(v);print(*v)
 show('scenario','metric','n','pred','obs','bias','mae','rmse','p95abs','wape_percent','positive_est','true_positive')
 for n,v in sorted(a.items()):
    def score(label,x,y):
        if not len(x):return
        d=x-y
        show(n,label,len(x),*[round(z,4) for z in [x.mean(),y.mean(),d.mean(),abs(d).mean(),np.sqrt((d*d).mean()),np.percentile(abs(d),95),100*abs(d).sum()/y.sum() if y.sum() else np.nan]],sum(x>0),sum((x>0)&(y>0)))
    score('start',*s[n][:,1:].T)
    score('commit',*v[:,8:10].T)
    score('kv',*v[:,6:8].T)
    score('wait',*v[:,3:5].T)
    score('fifo',v[:,10],v[:,4])
    for k,mask in [('delayed',v[:,4]>0),('HOL',v[:,5]==1),('other',(v[:,4]>0)&(v[:,5]==0))]:
        score(k,*v[mask,3:5].T)
        score(k+"_fifo",v[mask,10],v[mask,4])
