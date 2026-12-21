"""Group-level reconciliation of passports, test-data signatures and boreholes, sensitivity of the borehole counts to the
identity criterion, and (if a scan table is given) rule-by-rule scan verification.
Usage: python identity_check.py <records_flags.csv> <ids.csv> <out.json> [verify_scan.csv]
records_flags.csv is written by passport_check.py. The scan table exists only for the confidential passports."""
import sys, re, json
import numpy as np, pandas as pd
RULES = dict(R1='R1_spec_capacity', R4='R4_level_below_screen', R5='R5_cement_below_screen_top', R6='R6_submergence',
             R7='R7_pump_in_screen', R8='R8_pump_exceeds_yield', R9='R9_head_reserve')
f = pd.read_csv(sys.argv[1]); ids = pd.read_csv(sys.argv[2], dtype=str)
f['loc'] = ids.lat.fillna('') + '|' + ids.lon.fillna('')

def merged(keys):
    """Connected components of passports that share one of the keys; empty coordinates never link passports."""
    p = list(range(len(f)))
    def root(i):
        while p[i] != i: i = p[i]
        return i
    for k in keys:
        for _, g in f[f[k] != '|'].groupby(k):
            for j in g.index[1:]: p[root(j)] = root(g.index[0])
    return np.array([root(i) for i in range(len(f))])

out = {'groups': {}, 'identity': {}}
for _, g in f.groupby('sig'):
    n, numbers, bores = len(g), g.wn.nunique(), g.well.nunique()
    c = 'single' if n == 1 else 'repeated' if numbers > 1 else 'reissue' if bores == 1 else 'unresolved'
    d = out['groups'].setdefault(c, dict(groups=0, passports=0, pairs=0, same_borehole_pairs=0, boreholes=0, sizes={}))
    d['groups'] += 1; d['passports'] += n; d['pairs'] += n * (n - 1) // 2; d['boreholes'] += bores
    d['same_borehole_pairs'] += int(sum(k * (k - 1) // 2 for k in g.well.value_counts())); d['sizes'][n] = d['sizes'].get(n, 0) + 1
for name, keys in (('number and coordinates', ['well']), ('number only', ['wn']), ('coordinates only', ['loc', 'well'])):
    c = merged(keys); cnt = lambda mask: int(len(set(c[mask.to_numpy(bool)])))
    out['identity'][name] = dict(boreholes=len(set(c)), equipped=cnt(f.equipped), R10=cnt(f.R10_copied_test_data), **{k: cnt(f[v]) for k, v in RULES.items()})
out['max_passports_per_borehole'] = int(f.well.value_counts().max())
b = f[(f.s > 0) & ~f.R4_level_below_screen & ~f.R1_spec_capacity]
out['injection_source'] = dict(passports=len(b), signatures=int(b.sig.nunique()), fail_R5_R9=int(b[[RULES[k] for k in ('R5', 'R6', 'R7', 'R8', 'R9')]].any(axis=1).sum()), R10=int(b.R10_copied_test_data.sum()))
if len(sys.argv) > 4:
    f['id'] = f.rec.str[1:].astype(int); m = pd.read_csv(sys.argv[4]).merge(f, on='id', suffixes=('_v', ''))
    num = lambda x: pd.to_numeric(x, errors='coerce')
    hs, Q, s, q, zp, zc = (num(m[c]) for c in ('hs_v', 'Q_v', 's_v', 'qs', 'depth_v', 'cement')); hd = hs + s
    lim = m.screen.map(lambda x: [float(v) for v in re.findall(r'[\d.]+', x)] if isinstance(x, str) else [np.nan])
    zt, zb = lim.map(lambda v: v[0]), lim.map(lambda v: v[-1])
    d = m.pump32.fillna('').str.extract(r'(\d+)-(\d+)-(\d+)'); Qn, Hn = num(d[1]) / 3.6, num(d[2]); eq, al = m.equipped, pd.Series(True, index=m.index)
    test = dict(R1=(al, [Q, s, q], (q - Q / s).abs() / (Q / s) > .15), R4=(al, [hd, zb], hd > zb), R5=(al, [zc, zt], zc > zt), R6=(eq, [zp, hd], zp - hd < 3),
                R7=(eq, [zp, zt], zp > zt), R8=(eq, [Qn, Q], Qn > Q), R9=(eq, [Hn, hd], Hn - hd < 28))
    out['scan'] = {}
    for k, (app, need, res) in test.items():
        fl = m[RULES[k]]; ok = app & pd.concat(need, axis=1).notna().all(axis=1)
        out['scan'][k] = dict(flags=int(f[RULES[k]].sum()), readable=int((fl & ok).sum()), confirmed=int((fl & ok & res).sum()),
                              unflagged_readable=int((~fl & ok).sum()), unflagged_agree=int((~fl & ok & ~res).sum()))
json.dump(out, open(sys.argv[3], 'w', encoding='utf-8'), indent=1); print(json.dumps(out))