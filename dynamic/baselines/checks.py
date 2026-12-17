import config as c, policies as p, simulator, legacy
from compare import methods

def case(module,y,second=5000,first=100):
    e=module.EdgeSimulator(0,100,200,False,servers=c.SERVERS[:2])
    e.reset(1)
    for reqs,dest in [([(0,first,y)],[0]), ([(1,second,200),(2,5100,200)],[0,1])]:
        e.reqs=reqs
        for i,l,_ in reqs:
            e.lin[i]=l
            e.pred[i]=300 if i==0 else 200
            e.arrive[i]=e.t
        e.view=[(i,l,e.pred[i]) for i,l,_ in reqs]
        e.rid+=len(reqs)
        e.step(dest)
    e.view=[(3,500,200)]
    e.reqs=[(3,500,200)]
    e.lin[3]=500
    e.pred[3]=200
    e.arrive[3]=e.t
    visible=(tuple(e.clock),tuple(sorted(e.finish.items())),
             tuple((e.kv(j),e.committed_pred(j),e.queued_pred(j),
                    tuple((a[2],a[0],e.rem_pred(a)) for a in e.active[j]),
                    tuple(r[:2] for r in e.wait[j]),
                    tuple(r[:2] for r in getattr(e,'pending',[[],[]])[j])) for j in range(e.S)))
    routes=tuple(m(e)[0] for m in methods.values())
    return e,visible,routes

for mod in [legacy,simulator]:
    pair=[case(mod,y) for y in (260,360)]
    for e,v,r in pair:print(mod.__name__,e.t,e.clock,e.finish,'PGS',r[0])
    if mod==legacy:assert [a[2][0] for a in pair]==[0,1]
    else:assert pair[0][1:]==pair[1][1:] and not any(a[0].finish for a in pair)
count=0
for first in (100,800,2500,5500):
    for second in (100,2499,2500,5000,15000):
        for y in (330,350,360,1000):
            a=case(simulator,320,second,first)
            b=case(simulator,y,second,first)
            assert a[1:]==b[1:] and 0 not in a[0].finish
            count+=1
            for e,v,r in (a,b):
                for i in range(40):
                    done=e.step([r[0]] if i==0 else [])
                    assert all(f<=e.t for f in e.finish.values())
                    if done:break
                assert len(e.finish)==4 and e.peak<=1
print('PASS:',count,'paired states and routes, plus drain checks')
