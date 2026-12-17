from pathlib import Path
s=Path('policies.py').read_text().replace('    idx = range(len(reqs))','''    truth=[env.committed(j)+env.queued(j)+sum(a[0]+a[1] for a in env.held[j]) for j in range(S)]
    for j in range(S):
        if truth[j]: env.snap.append((st[j]["com"],truth[j]))
    idx = range(len(reqs))''').replace('best = (c, j)','best = (c, j, wait)').replace('            d["kv"] +=','''            truth[j]+=r[1]+env.reqs[k][2]
            env.obs[r[0]]=(best[2],d["kv"]+r[1]+r[2]/2,d["com"]+need,truth[j],env.reqs[k][2],j)
            d["kv"] +=''')
s="from fifo import forecast\n"+s.replace("    truth=[","    prior=[[] for _ in range(S)]\n    truth=[").replace("            truth[j]+=","            alt=forecast(env,j,r,prior) if st[j][\"com\"]+need>env.M[j] else 0\n            prior[j].append(r)\n            truth[j]+=").replace("env.reqs[k][2],j)","env.reqs[k][2],j,alt)")
Path('logged_policies.py').write_text(s)
