from compare import env,S,P,C
variants={'Full':{},'NoC1':dict(c1=False),'Frozen':dict(rollout=False),'NoQueue':dict(queue=False),'NoInterference':dict(interference=False),'NoAux':dict(mem_wait=False,kv_ext=False),'NoOrder':dict(order=False)}
def test(x):
 n,k,m=x;e=env(n)
 z=S.run(e,lambda state:P.pgs(state,**variants[m]),k)
 return [n,k,m,*z,len(e.arrive)]
