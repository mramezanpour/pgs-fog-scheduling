"""Run the exploratory training experiment."""
import sys,os,time,csv,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import numpy as np
try:
    import torch as T
    from torch import nn
except ImportError:
    raise ImportError('Install PyTorch in the active Python environment.')
import ly_config as C,ly_policies as P
from ly_engine import EdgeSimulator

SCALE=100000.0
USE_CUDA=True
DEVICE='cuda' if USE_CUDA and T.cuda.is_available() else 'cpu'
T.set_num_threads(1)
T.backends.cudnn.deterministic=True
T.backends.cudnn.benchmark=False
G=.98
def tensor(x):
    return T.as_tensor(np.asarray(x),dtype=T.float32,device=DEVICE)
def mlp(d):
    return nn.Sequential(nn.Linear(d,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,1))
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor=mlp(16);self.critic=mlp(91)
        self.memory=nn.LSTM(115,64,num_layers=2,batch_first=True)
        self.head=nn.Linear(64,1)
def features(e,Q,eta):
    f=np.column_stack([e.server_features(),np.maximum(0,e.clock-e.t),eta,Q,[len(q)/10 for q in e.wait]])
    f=np.log1p(f)
    req=np.array([r[1:] for r in e.view],float).reshape(-1,2)
    z=np.r_[f.ravel(),len(req)/40,np.log1p(req.sum(0)/10000)]
    x=np.empty((len(req),8,16));x[:,:,:11]=f
    p,y=req.T
    x[:,:,11:]=np.log1p(np.stack([np.broadcast_to(p[:,None]/1000,x.shape[:2]),np.broadcast_to(y[:,None]/200,x.shape[:2]),p[:,None]/e.vpre,y[:,None]*e.t0,(p+y)[:,None]/e.M],axis=2))
    return x,z,req
def optimize(net,opts,buf,terminal):
    X,Z,A,old,R,history=zip(*buf)
    x,z,a,r,h=tensor(np.concatenate(X)),tensor(Z),tensor(np.concatenate(A)).long(),tensor(R),tensor(history)
    n=len(buf)
    idx=T.repeat_interleave(T.arange(n,device=DEVICE),T.tensor(list(map(len,A)),device=DEVICE))
    def step(loss,opt):
        opt.zero_grad();loss.backward()
        nn.utils.clip_grad_norm_(opt.param_groups[0]['params'],1.,error_if_nonfinite=True)
        opt.step()
    with T.no_grad():
        v=net.critic(z).flatten()
        last=0. if terminal is None else net.critic(tensor(terminal)).item()
        target=(r*G**T.arange(n,device=DEVICE)).sum()+G**n*last
    def predict():
        return net.head(net.memory(h[None])[0]).flatten()
    for _ in range(10):
        loss=(predict()-target).square().mean()
        step(loss,opts[2])
    with T.no_grad():
        pred=predict()
        rew=T.diff(pred,prepend=T.zeros_like(pred[:1]))
        assert abs(float(rew.sum()-pred[-1]))<1e-4
        delta=rew+G*T.cat((v[1:],tensor([last])))-v
        for j in range(n-2,-1,-1):delta[j]+=G*.95*delta[j+1]
        ret=v+delta;adv=(delta-delta.mean())/(delta.std(unbiased=False)+1e-7)
    for epoch in range(10):
        lp=net.actor(x).squeeze(-1).log_softmax(-1).gather(1,a[:,None]).flatten()
        joint=T.zeros(n,device=DEVICE).index_add(0,idx,lp)
        logratio=joint-tensor(old)
        if epoch==0:assert logratio.abs().max()<.002
        ratio=logratio.clamp(-20,20).exp()
        step(-T.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean(),opts[0])
        step((net.critic(z).flatten()-ret).square().mean(),opts[1])
    return float(loss.detach()),float(((ratio-1).abs()>.2).float().mean()),float(target),float(pred[-1]),float((rew*G**T.arange(n,device=DEVICE)).sum())
diagnostics=[]
def episode(name,method,seed,Tslots,H,model=None,opts=None):
    start=time.perf_counter()
    e=EdgeSimulator(*(C.S5_SCENARIO if name=='S5' else C.SCENARIOS[name]),hw=C.HW_8B if name=='S5' else C.HW_1B,t_slots=Tslots)
    e.reset(seed);rng=np.random.default_rng(seed+60000)
    Q=np.zeros(8);eta=Q.copy();balance=method=='LYREO-A'
    buf=[];logs=[];pen=total=0.;active=0;dev=[];hi=[];empty=np.zeros(8)
    if opts:initial=T.cat([p.detach().flatten() for p in model.actor.parameters()]).clone()
    for t in range(Tslots):
        if model is None:a=P.pgs(e) if e.view else []
        else:
            x,z,req=features(e,Q,eta)
            with T.no_grad():lp=model.actor(tensor(x)).squeeze(-1).log_softmax(-1).cpu().numpy()
            a=(lp+rng.gumbel(size=lp.shape)).argmax(1)
            old=lp[np.arange(len(a)),a].sum()
            hist=np.concatenate([z, np.bincount(a,minlength=8)/40] + [np.bincount(a,weights=b,minlength=8)/10000 for b in req.T])
        before=len(e.failed)
        done=e.step(a)
        if t==Tslots-1:
            while not done:done=e.step([])
        last=max([e.t-1,*e.cost,*e.integral]) if t==Tslots-1 else t
        reward=0.
        for j in range(t,last+1):
            eta=e.integral.get(j,empty)
            assert eta.max()<=1.000001
            y=(eta-eta.mean())**2
            price=float(Q@y)
            if j<Tslots:
                dev.append(y.mean());hi.append(np.mean(e.maxkv.get(j,empty)>.9))
                active+=int(price>0)
            if balance:Q=np.maximum(0,Q+y-.01)
            reward-=.5*e.cost.get(j,0.)+price;pen+=price
        reward-=100*(len(e.failed)-before)
        if t==Tslots-1: reward-=100*(len(e.arrive)-len(e.finish)-len(e.failed))
        total+=reward
        if opts:
            buf.append((x,z,a,old,reward/SCALE,hist))
            if len(buf)==H or t==Tslots-1:
                diagnostic=optimize(model,opts,buf,None if t==Tslots-1 else features(e,Q,eta)[1])
                logs.append(diagnostic)
                diagnostics.append(dict(method=method,seed=seed,end_slot=t+1,steps=len(buf),mse=diagnostic[0],clip_fraction=diagnostic[1],target=diagnostic[2],prediction=diagnostic[3],discounted_shaped=diagnostic[4]))
                buf=[]
    lat=np.array([v-e.arrive[i] for i,v in e.finish.items()])
    assert np.isclose(lat.sum(),sum(e.cost.values()))
    assert balance or pen==0
    change=float((T.cat([p.detach().flatten() for p in model.actor.parameters()])-initial).norm()) if opts else 0
    if opts:assert change>0
    digest=hashlib.sha256(str((e.arrive,e.lin,e.pred)).encode()).hexdigest()
    return dict(case=name,method=method,seed=seed,slots=Tslots,arrivals=len(e.arrive),unfinished=len(e.arrive)-len(lat),failed=len(e.failed),mean_s=lat.mean(),p99_s=np.percentile(lat,99),deviation=np.mean(dev),high_kv=np.mean(hi),penalty=pen,active_slots=active,raw_return=total,actor_change=change,predictor_mse=np.mean(logs,0)[0] if logs else '',seconds=time.perf_counter()-start,inputs=digest)
def save_csv(file,rows):
    tmp=file.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    os.replace(tmp,file)
def main(epochs=30,seeds=(4100,4101,4102,4103,4104),slots=800,eval_slots=150,folder='results_scale'):
    out=ROOT/folder;out.mkdir(exist_ok=True)
    config=dict(reward_divisor=SCALE,episodes=epochs,seeds=list(seeds),slots=slots,eval_slots=eval_slots,init=1,H=250,device=DEVICE,torch=str(T.__version__),numpy=np.__version__)
    print(config,flush=True)
    path=out/'settings.json'
    if path.exists() and json.loads(path.read_text())!=config:raise ValueError('Rename the previous output folder before changing settings.')
    path.write_text(json.dumps(config,indent=2))
    start=time.perf_counter();train=[];val=[];checks={}
    for seed in seeds:
        r=episode('S5','PGS',seed,eval_slots,250)
        checks[seed]=r['inputs'];val.append(dict(epoch=0,**r))
    def report():
        save_csv(out/'validation.csv',val)
        if train:save_csv(out/'training.csv',train)
        summary=[]
        for method,k in dict.fromkeys((r['method'],r['epoch']) for r in val):
            group=[r for r in val if r['method']==method and r['epoch']==k]
            assert len(group)==len(seeds)
            summary.append(dict(method=method,epoch=k,unfinished=sum(r['unfinished'] for r in group),**{field:np.mean([r[field] for r in group]) for field in ('mean_s','p99_s','deviation','high_kv')}))
        save_csv(out/'summary.csv',summary)
    for method in ('LYREO-A','NoLB-A'):
        T.manual_seed(1);m=Model().to(DEVICE)
        opts=[T.optim.Adam(list(w),lr=.0003) for w in [m.actor.parameters(),m.critic.parameters(),list(m.memory.parameters())+list(m.head.parameters())]]
        ck=out/(method+'.pt');rows=[];scores=[]
        diagnostics.clear()
        if ck.exists():
            state=T.load(ck,map_location=DEVICE,weights_only=True)
            m.load_state_dict(state['model'])
            rows,scores,record=json.loads(state['history']);diagnostics.extend(record)
            for opt,s in zip(opts,state['opts']):opt.load_state_dict(s)
        for k in range(len(rows),epochs+1):
            if k in (0,3,5,10,15,20,25,epochs) and not any(r['epoch']==k for r in scores):
                for seed in seeds:
                    r=episode('S5',method,seed,eval_slots,250,m)
                    assert r['inputs']==checks[seed]
                    scores.append(dict(epoch=k,**r))
                print('Validation',method,k,round(np.mean([r['mean_s'] for r in scores[-len(seeds):]]),4),flush=True)
            tmp=ck.with_suffix('.tmp')
            T.save(dict(model=m.state_dict(),opts=[o.state_dict() for o in opts],history=json.dumps([rows,scores,diagnostics],default=float)),tmp)
            os.replace(tmp,ck)
            if diagnostics:save_csv(out/(method+'_diagnostics.csv'),diagnostics)
            if k in (0,3,5,10,15,20,25,epochs):
                T.save(m.state_dict(),out/(method+'_epoch'+str(k)+'.pt'))
            if k==epochs:break
            r=episode('S5',method,801000+k,slots,250,m,opts)
            if method=='NoLB-A':assert train[k]['inputs']==r['inputs']
            rows.append(dict(epoch=k+1,**r))
            print(method,k+1,'/',epochs,round(r['seconds'],2),'s',flush=True)
        train.extend(rows);val.extend(scores);report()
    print('Finished',round(time.perf_counter()-start,1),'s',out,flush=True)
if __name__=='__main__':main()
