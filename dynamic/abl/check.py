import csv,statistics
def report():
 rows=list(csv.DictReader(open('runs.csv')))
 assert len(rows)==210
 ref={(r['scenario'],r['seed']):r for r in csv.DictReader(open('greedy.csv')) if r['method']=='PGS'}
 for r in rows:
    a=ref[r['scenario'],r['seed']]
    assert a['arrivals']==r['arrivals']
    if r['method']=='Full':
        assert all(abs(float(r[k])-float(a[k]))<1e-10 for k in ['mean','p99','unfinished'])
 with open('summary.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow('scenario variant mean_s change_pct slower_pairs unfinished'.split())
    for n in sorted(set(r['scenario'] for r in rows)):
        for m in dict.fromkeys(r['method'] for r in rows):
            g=[r for r in rows if r['scenario']==n and r['method']==m]
            assert len(set(r['seed'] for r in g))==len(g)==10
            x=[float(r['mean']) for r in g];y=[float(ref[n,r['seed']]['mean']) for r in g]
            w.writerow([n,m,statistics.mean(x),100*(sum(x)/sum(y)-1),sum(i>j for i,j in zip(x,y)),sum(int(r['unfinished']) for r in g)])
if __name__=='__main__':report()
