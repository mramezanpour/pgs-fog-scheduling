import csv
rows=list(csv.DictReader(open('rollout.csv')))
assert len({(r['scenario'],r['seed'],r['slot']) for r in rows})==500
with open('summary.csv','w',newline='') as f:
 w=csv.writer(f)
 w.writerow('scenario requests rank_change assignment_change type_change order_only fixed_order pressure_possible certified certified_flips certified_pressure slots_first slots_full'.split())
 for n in sorted(set(r['scenario'] for r in rows))+['All']:
    a=[r for r in rows if n=='All' or n==r['scenario']]
    row=[n,len(a),sum(r['rank']!=r['noisy_rank'] for r in a),*[sum(int(r[k]) for r in a) for k in ['flip','type_change','order_only','fixed_order','pressure','certified']],*[sum(int(r[k]) for r in a if int(r['certified'])) for k in ['flip','pressure']],sum(int(r['certified']) for r in a if int(r['rank'])==0),sum(int(r['certified']) for r in a if int(r['rank'])==int(r['size'])-1)]
    print(*row);w.writerow(row)
