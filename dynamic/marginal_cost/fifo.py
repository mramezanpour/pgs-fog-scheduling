import math
def forecast(e,j,r,prior):
    # Keep only already assigned jobs preceding the candidate in the FIFO.
    M=int(e.M[j])
    def job(i,p):return (p,e.pred[i])
    q=[job(i,p) for i,p,_ in e.wait[j]]+[(p,h) for i,p,h in prior[j] if i<r[0]]+[(r[1],r[2])]
    delay=max(0,e.clock[j]-e.t)
    live=[(a[0]+e.rem_pred(a),delay+e.rem_pred(a)*e.tau(j,e.kv(j))) for a in e.active[j]]
    for i,p,_ in e.pending[j]:live.append((min(M,p+e.pred[i]),delay+e.pred[i]*e.tau(j,e.kv(j)+p)))
    for a in reversed(e.held[j]):
        live.append((a[0]+e.rem_pred(a),delay+e.rem_pred(a)*e.tau(j,e.kv(j))))
    k=0; t=0
    while True:
        live=[x for x in live if x[1]>t]
        used=sum(x[0] for x in live)
        start=k
        while k<len(q) and used+min(M,sum(q[k]))<=M:
            used+=min(M,sum(q[k]));k+=1
        if k==len(q):return t
        if k>start:
            pre=sum(p for p,h in q[start:k])/e.vpre[j]
            delay=max(t,delay)+pre
            for p,h in q[start:k]:live.append((min(M,p+h),delay+h*e.tau(j,used)))
        t=max(t+1,math.ceil(min(x[1] for x in live)))
