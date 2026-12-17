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
 return e
