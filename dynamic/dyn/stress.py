import simulator,random
def case(M,requests):
 e=simulator.EdgeSimulator(0,1,1,False,servers=['3080'],t_slots=1)
 e.reset(1);e.M[0]=M
 e.reqs=[(i,p,y) for i,(p,y,h) in enumerate(requests)]
 e.pred={i:h for i,(p,y,h) in enumerate(requests)}
 e.lin={i:p for i,(p,y,h) in enumerate(requests)}
 while not e.step([0]*len(e.reqs)): pass
 assert e.peak<=1 and e.pauses==e.resumes
 assert set(e.finish)|e.failed==set(e.pred)
 assert e.failed=={i for i,(p,y,h) in enumerate(requests) if p+y>M}
 return e.pauses,e.resumes,len(e.failed)
if __name__=='__main__':
 print("forced",case(100,[(30,60,2),(30,60,2)]))
 print("oversize",case(100,[(90,11,1),(100,2,1),(10,90,1000)]))
 rng=random.Random(24)
 pauses=0
 for k in range(1000):
    M=rng.randrange(30,300)
    req=[]
    for _ in range(12):
        p=rng.randrange(1,M//3)
        req.append((p,rng.randrange(1,M-p+1),rng.randrange(1,5)))
    pauses+=case(M,req)[0]
 print("1000 cases, 12000 feasible requests, pauses",pauses)
