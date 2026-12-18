"""C10: H100 vs RTX 5080. Writes results/C10/c10_summary.csv and prints the table.
Per (dataset, M): base time and bandwidth, prune/base, best pool (K, BT) and speedup, on both GPUs.
base_ratio and pool_ratio are RTX 5080 time divided by H100 time."""
import csv, glob, os, statistics as st, collections as co
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
def load(globs, dev):
    g = co.defaultdict(list)
    for pat in globs:
        for f in glob.glob(os.path.join(root, pat)):
            for r in csv.DictReader(open(f)):
                if r['device'] != dev: continue
                if r['method'] not in ('base', 'prune', 'pool'): continue
                assert r['identical'] in ('1', '') and (r['identical'] == '1' or r['method'] == 'base'), (f, r)
                g[(r['dataset'], int(r['M']), r['method'], r['K'], r['BT'])].append(r)
    out = {}
    for k, rs in g.items():
        out[k] = (st.median(float(r['time_s']) for r in rs), int(rs[0]['N']), int(rs[0]['D']))
    return out
h = load(['C10/*-1203-1310.csv'], 'H100')
r = load(['E3/*.csv'], 'rtx5080')
rows = []
for (ds, m, meth, K, BT), (t, N, D) in sorted(h.items()):
    if meth != 'base': continue
    row = {'dataset': ds, 'M': m}
    for name, src in (('h100', h), ('5080', r)):
        tb = src[(ds, m, 'base', '', '')][0]
        tp = src[(ds, m, 'prune', '', '')][0]
        pools = {(k[3], k[4]): v[0] for k, v in src.items() if k[:3] == (ds, m, 'pool')}
        (bk, bbt), best = min(pools.items(), key=lambda kv: kv[1])
        row.update({f'{name}_base_s': round(tb, 4), f'{name}_base_GBps': round(N * D * 4 * (m - 1) / tb / 1e9),
                    f'{name}_prune_x': round(tb / tp, 2), f'{name}_pool_s': round(best, 4),
                    f'{name}_K': bk, f'{name}_BT': bbt, f'{name}_pool_x': round(tb / best, 1)})
    row['base_ratio'] = round(row['5080_base_s'] / row['h100_base_s'], 2)
    row['pool_ratio'] = round(row['5080_pool_s'] / row['h100_pool_s'], 2)
    rows.append(row)
with open(os.path.join(root, 'C10', 'c10_summary.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); w.writeheader(); w.writerows(rows)
for x in rows:
    print(f"{x['dataset'][:8]:8} M={x['M']:5} | H100 base {x['h100_base_s']:7.3f}s {x['h100_base_GBps']:5}GB/s prune {x['h100_prune_x']:.2f} pool {x['h100_pool_s']:.3f} K{x['h100_K']}/{x['h100_BT']} {x['h100_pool_x']:5}x"
          f" | 5080 base {x['5080_base_s']:7.3f}s {x['5080_base_GBps']:4}GB/s pool {x['5080_pool_x']:5}x K{x['5080_K']}/{x['5080_BT']} | 5080/H100 time: base {x['base_ratio']} pool {x['pool_ratio']}")
