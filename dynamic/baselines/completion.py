"""LYREO-inspired adaptation, not author code. CPU, NumPy."""
import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
from compare import *
from pathlib import Path
def net(rng,n,h,m):
 return [rng.normal(size=(n,h))/np.sqrt(n),np.zeros(h),rng.normal(size=(h,m))*.04,np.zeros(m)]
def forward(w,x):
 h=np.tanh(x@w[0]+w[1]);return h,h@w[2]+w[3]
def back(w,x,h,dy):
 dh=(dy@w[2].T)*(1-h*h)
 return [x.T@dh,dh.sum(0),h.T@dy,dy.sum(0)]
class Adam:
 def __init__(self,completion_weights,lr):
    self.w=completion_weights;self.lr=lr;self.m=[0]*len(completion_weights);self.v=self.m.copy();self.t=0
 def step(self,grads):
    self.t+=1
    for i,(w,g) in enumerate(zip(self.w,grads)):
        g=np.clip(g,-1,1)
        self.m[i]=.9*self.m[i]+.1*g;self.v[i]=.999*self.v[i]+.001*g*g
        w-=self.lr*self.m[i]/(1-.9**self.t)/(np.sqrt(self.v[i]/(1-.999**self.t))+1e-8)
def redistribute(opt,X,target):
 W,b,v=opt.w
 h=np.zeros(16);c=h.copy();cache=[];pred=[]
 for x in X:
    a=np.r_[x,h];z=a@W+b
    i,f,o=np.split(1/(1+np.exp(-np.clip(z[:48],-30,30))),3);g=np.tanh(z[48:])
    prev=c;c=prev*f+i*g;h=o*np.tanh(c)
    cache.append((a,i,f,o,g,prev,c,h));pred.append(h@v)
 dw=np.zeros_like(W);db=np.zeros_like(b);dv=np.zeros_like(v);dh=dc=np.zeros(16)
 for (a,i,f,o,g,prev,c,h),y in zip(cache[::-1],pred[::-1]):
    dy=(y-target)/len(X);dv+=h*dy;dh=dh+v*dy
    u=np.tanh(c);dc=dc+dh*o*(1-u*u)
    dz=np.r_[dc*g*i*(1-i),dc*prev*f*(1-f),dh*u*o*(1-o),dc*i*(1-g*g)]
    dw+=np.outer(a,dz);db+=dz;dh=(W@dz)[-16:];dc=dc*f
 opt.step([dw,db,dv])
 return np.diff(np.r_[0,pred])
def state(e,Q):
 f=e.server_features();backlog=np.maximum(0,e.clock-e.t)
 z=np.r_[np.log1p(f).flatten(),np.log1p(backlog),len(e.view)/e.rate,Q]
 return z,backlog,f
def act(e,Q,w,rng=None):
 z,bl,f=state(e,Q);n=len(e.view)
 x=np.zeros((n,8,13));x[:,:,:7]=np.log1p(f);x[:,:,7]=np.log1p(bl);x[:,:,8]=Q
 work=bl+np.array([sum(r[1] for r in q) for q in e.wait])/e.vpre
 out=[];prob=[];bias=[]
 noise=None if rng is None else rng.gumbel(size=(n,8))
 for k,(_,p,y) in enumerate(e.view):
    t=work+p/e.vpre
    x[k,:,9]=np.log1p(t);x[k,:,10]=np.log1p(p/e.vpre);x[k,:,11]=np.log1p(y*e.t0);x[k,:,12]=np.log1p((p+y)/e.M)
    prior=-np.minimum(30,4*(t-t.min())/(.01+p/4000))
    score=forward(w,x[k])[1].ravel()+prior
    j=int(np.argmax(score if noise is None else score+noise[k]));work[j]=t[j];out.append(j)
    if rng is not None:
        b=np.exp(score-score.max());prob.append(b[j]/b.sum());bias.append(prior)
 return out,z,x,prob,bias
def balance(e,Q):
 load=np.array([e.kv(j) for j in range(8)])/e.M
 v=(load-load.mean())**2-.01
 return np.maximum(0,Q+v),Q@v
def train(arg):
 n,seed=arg;e=env(n);rng=np.random.default_rng(seed)
 actor=Adam(net(rng,13,16,1),.003);critic=Adam(net(rng,73,24,1),.005)
 lstm=Adam([rng.normal(size=(97,64))*.1,np.zeros(64),rng.normal(size=16)*.03],.003)
 G=.98;logs=[]
 for ep in range(32):
    e.reset(900000+100*seed+ep);Q=np.zeros(8);seen=set();xs=[];zs=[];acts=[];ps=[];bs=[];rewards=[];which=[];shares=[]
    for t in range(32):
        a,z,x,prob,bias=act(e,Q,actor.w,rng)
        zs.append(z);shares.append(np.bincount(a,minlength=8)/max(1,len(a)))
        if a:xs.append(x);ps.extend(prob);bs.extend(bias);acts.extend(a);which.extend([t]*len(a))
        e.step(a);Q,penalty=balance(e,Q)
        new=e.finish.keys()-seen;seen.update(new)
        outstanding=sum(e.finish[i]-e.arrive[i] for i in new)
        rewards.append(-((outstanding+10*len(e.failed))/e.rate+penalty)/20)
    Z=np.array(zs);X=np.concatenate(xs);A=np.array(acts);idx=np.arange(len(A))
    V=forward(critic.w,np.vstack([Z,state(e,Q)[0]]))[1].ravel()
    target=np.dot(rewards,G**np.arange(32))+G**32*V[-1]
    inc=redistribute(lstm,np.column_stack([Z,shares]),target)
    # Add temporal credit with zero discounted sum.
    shape=inc.copy();shape[-1]-=np.dot(inc,G**np.arange(32))/G**31
    td=np.array(rewards)+.1*shape+G*V[1:]-V[:-1]
    for t in range(30,-1,-1):td[t]+=G*.95*td[t+1]
    ret=V[:-1]+td;adv=((td-td.mean())/(td.std()+1e-8))[which]
    for _ in range(4):
        h,v=forward(critic.w,Z);critic.step(back(critic.w,Z,h,(v-ret[:,None])/32))
        flat=X.reshape(-1,13);h,v=forward(actor.w,flat);s=v.reshape(-1,8)+bs
        b=np.exp(s-s.max(1,keepdims=True));b/=b.sum(1,keepdims=True)
        ratio=b[idx,A]/ps
        coef=adv*ratio*np.where(adv>=0,ratio<1.2,ratio>.8)/len(A)
        b[idx,A]-=1;actor.step(back(actor.w,flat,h,(coef[:,None]*b).reshape(-1,1)))
    logs.append([ep,sum(rewards),Q.sum(),np.mean(np.abs(td))])
 np.savez(f'completion_weights/{n}_{seed}.npz',*actor.w,logs=logs)
def evaluate(arg):
 n,k=arg;rows=[]
 for seed in (1,2,3):
    w=np.load(f'completion_weights/{n}_{seed}.npz');actor=[w[f'arr_{i}'] for i in range(4)]
    e=env(n);e.reset(k);Q=np.zeros(8)
    while True:
        a=act(e,Q,actor)[0] if e.view else []
        if e.step(a):break
        Q,_=balance(e,Q)
    lat=[v-e.arrive[i] for i,v in e.finish.items()]
    rows.append([n,k,seed,np.mean(lat),np.percentile(lat,99),len(e.arrive)-len(lat),len(e.arrive)])
 return rows
if __name__=='__main__':
 Path('completion_weights').mkdir(exist_ok=True)
 with ProcessPoolExecutor(int(__import__("os").environ.get("PGS_WORKERS", "7"))) as pool:
    list(pool.map(train,[(n,s) for n in cases for s in (1,2,3)]))
    with open('completion.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('scenario seed training_seed mean p99 unfinished arrivals'.split())
        for rows in pool.map(evaluate,[(n,k) for n in cases for k in C.EVAL_SEEDS]):w.writerows(rows);f.flush()
