import os,sys,csv,random,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from compare import env,cases,C,S,P,np
from upstream import NS,Load,MetricBasedFilter,RemainingStepsLoad
def dispatch(e):
    nodes={};used={}
    for j in range(e.S):
        wait=[a[1] for a in e.pending[j]+e.wait[j]]+[a[0] for a in e.held[j]]
        x=NS(instance_id=j,enable_defrag=False,num_running_requests=len(e.active[j]),num_waiting_requests=len(wait),num_available_gpu_blocks=int(e.M[j])-e.kv(j),num_blocks_all_waiting_requests=sum(wait))
        x.metric=RemainingStepsLoad.compute_instance_load(x);nodes[j]=x;used[j]=0
    out=[];policy=Load();flt=MetricBasedFilter('metric')
    for _,prompt,_ in e.view:
        candidates,counts=flt.filter(nodes,used)
        if not candidates: e.fallback+=1;candidates,counts=nodes,used
        j=policy.select('neutral',counts,candidates,{})
        x=nodes[j];out.append(j);used[j]+=1
        x.num_waiting_requests+=1;x.num_blocks_all_waiting_requests+=prompt
        x.metric=RemainingStepsLoad.compute_instance_load(x)
    return out
from ae import dispatch as ae_dispatch
def trial(job):
    name,k=job;random.seed(40000+k);results=[]
    for key,fn in [('PGS',P.pgs),('Llumnix-AE',ae_dispatch)]:
        if name=='Azure':
            import run_trace
            run_trace.methods[key]=fn
            e=run_trace.trial(1000,key)
        else:
            e=env(name);S.run(e,fn,k)
        lat=[v-e.arrive[i] for i,v in e.finish.items()]
        digest=hashlib.sha256(str((e.arrive,e.lin,e.pred)).encode()).hexdigest()
        results.append([name,k,key,len(e.arrive),len(e.arrive)-len(lat),np.mean(lat),np.percentile(lat,99),e.fallback,digest])
    assert results[0][-1]==results[1][-1]
    if name!='Azure':
        with open(root/'greedy.csv') as f:r=next(r for r in csv.DictReader(f) if r['scenario']==name and r['method']=='PGS' and int(r['seed'])==k)
        assert np.allclose(results[0][5:7],[float(r['mean']),float(r['p99'])],rtol=0,atol=1e-9)
    return results
if __name__=='__main__':
    os.chdir(root)
    from concurrent.futures import ProcessPoolExecutor
    jobs=[('Azure',0)]+[(n,k) for n in cases for k in C.EVAL_SEEDS]
    with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "6"))) as pool,open('artifact_runs.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('scenario seed method arrivals unfinished mean p99 fallback inputs'.split())
        for rows in pool.map(trial,jobs):w.writerows(rows);f.flush()
