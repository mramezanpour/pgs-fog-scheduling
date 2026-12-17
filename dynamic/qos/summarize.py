import csv,statistics
def summarize():
 rows=[r for path in ['runs.csv','stress.csv'] for r in csv.DictReader(open(path))]
 assert len(rows)==173
 with open('summary.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['scenario','runs',*list(rows[0])[2:]])
    for n,m in dict.fromkeys((r['scenario'],r['method']) for r in rows):
        g=[r for r in rows if (r['scenario'],r['method'])==(n,m)]
        assert len(g)==(1 if n=='Azure' else 10)
        w.writerow([n,len(g),m,*[statistics.mean(float(r[k]) for r in g) for k in list(g[0])[3:]]])
if __name__=='__main__':summarize()
