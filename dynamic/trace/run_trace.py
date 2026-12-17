from compare import methods, S, np, csv
from pathlib import Path
import os,hashlib,urllib.request
os.chdir(Path(__file__).resolve().parent)
file=Path('azure.csv')
if not file.exists():urllib.request.urlretrieve('https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/data/AzureLLMInferenceTrace_conv.csv',file)
assert hashlib.sha256(file.read_bytes()).hexdigest()=='2f1e5b666d4e3055fdbba98598ce2ec307767b9064e03e2fa46676dbcc7d0bf8'
with file.open() as f: rows=list(csv.reader(f))[1:]
times=np.array([r[0] for r in rows],dtype='datetime64[ns]')
ns=(times-times[0]).astype('int64')
assert np.all(np.diff(ns)>=0)
class Replay(S.EdgeSimulator):
 def _new(self):
    self.reqs=self.slots.get(self.t,[])
    self.view=[]
    for i,p,y in self.reqs:
        self.arrive[i]=ns[i]/1e9
        self.lin[i]=p
        self.pred[i]=215
        self.view.append((i,p,215))
def trial(ms,m):
 e=Replay(0,0,215,False)
 e.dt=ms/1000;e.slots={};e.batches=[]
 for i,(_,p,y) in enumerate(rows):
    t=((int(ns[i])+ms*1000000-1)//(ms*1000000))*e.dt
    e.slots.setdefault(t,[]).append((i,int(p),int(y)))
 e.t_slots=t+e.dt;e.reset(0)
 while not e.step(methods[m](e) if e.view else []):pass
 assert len(e.finish)==len(rows) and not e.failed
 latency=np.array([e.finish[i]-e.arrive[i] for i in range(len(rows))])
 return [ms,m,len(rows),len(e.batches),*np.mean(e.batches,axis=0),np.mean(np.ceil(ns/(ms*1e6))*e.dt-ns/1e9),latency.mean(),np.percentile(latency,99),e.peak]
if __name__=='__main__':
 with open('results.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('ms method completed batches req_per_batch tokens_per_batch wait_s mean_s p99_s peak'.split())
    for ms in (125,250,500,1000,2000):
        for m in ('PGS','PAG','PAG-F'):
            r=trial(ms,m);print(r,flush=True);w.writerow(r);f.flush()
