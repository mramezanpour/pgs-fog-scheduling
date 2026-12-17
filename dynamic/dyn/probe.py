import original,simulator,policies
def trial(module,y):
 e=module.EdgeSimulator(0,70,215,False,servers=['3080','3080'],t_slots=2)
 e.reset(1)
 e.M[:]=[6000,6000]
 e.reqs=[(0,500,y),(1,500,2500),(2,2550,2500)]
 e.pred={0:2200,1:2200,2:2200};e.lin={0:500,1:500,2:2550}
 e.view=[(0,500,2200),(1,500,2200),(2,2550,2200)]
 e.step([0,0,1])
 assert not e.finish
 e.view=[(3,100,200)]
 return len(e.active[0]),len(e.wait[0]),policies.pgs(e)[0]
if __name__=='__main__':
 for mod in (original,simulator):
    a,b=[trial(mod,y) for y in (2000,3000)]
    print(mod.__name__,a,b)
    assert (a==b)==(mod is simulator)
