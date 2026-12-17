"""Synthetic replica of the borehole-passport table (no real record is copied).

Levels, yields and screens are drawn from smoothed empirical distributions; errors of the same types and
numbers as found in the real archive are injected, so that passport_check.py reproduces the analysis.
Usage: python make_synthetic.py <real_passports.csv> <out_dir>
"""
import sys, os
import numpy as np, pandas as pd
REAL, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(97)
raw = pd.read_csv(REAL, sep=';', dtype=str)
num = lambda c: pd.to_numeric(raw.iloc[:, c], errors='coerce')
hs, Q, s, top, bot, cem, dep = num(2), num(4), num(5), num(8), num(9), num(15), num(14)
ok = s < 100
def draw(x, n, rel=0.15, lo=None):
    v = rng.choice(x.dropna().to_numpy(float), n) * (1 + rng.normal(0, rel, n))
    return np.round(np.maximum(v, lo if lo is not None else 0.1), 1)
n_bore = 55                                       # distinct test-data sets, as in the archive
T = pd.DataFrame({'hs': draw(hs[ok], n_bore, lo=2), 'Q': draw(Q[ok], n_bore, lo=1), 's': draw(s[ok], n_bore, lo=1)})
T['top'] = draw(top[ok], n_bore, lo=20); T['len'] = draw(bot[ok] - top[ok], n_bore, lo=10); T['bot'] = T.top + T.len
T['cem'] = np.round(np.minimum(T.top - rng.uniform(0, 40, n_bore), T.top), 0).clip(lower=10)
pumps = raw.iloc[:, 13].fillna('jihozlanmagan').to_numpy()
T['pump'] = rng.choice(pumps, n_bore)
T['depth'] = np.where(T.pump.str.startswith('ETsV'), np.round(T.hs + T.s + rng.uniform(5, 40, n_bore)), np.nan)
# expand to 97 passports: some test-data sets reused under other well numbers (copied data), some re-issued
reps = rng.multinomial(97 - n_bore, np.ones(n_bore) / n_bore) + 1
rows, wn = [], 20000
for i, k in enumerate(reps):
    base_no = wn + i
    for j in range(k):
        same_bore = j > 0 and rng.random() < 0.1      # few true re-issues, most repeats are copies
        r = T.iloc[i].to_dict()
        r['well_no'] = str(base_no) if (j == 0 or same_bore) else f'{base_no}{chr(65 + j)}'
        r['lat'] = round(39.8 + rng.random() * 0.45, 5) if not same_bore else None
        r['lon'] = round(66.0 + rng.random() * 0.45, 5) if not same_bore else None
        rows.append(r)
P = pd.DataFrame(rows).reset_index(drop=True)
for c in ('lat', 'lon'):
    P[c] = P[c].ffill()
P['qs'] = np.round(P.Q / P.s, 2)
# inject the error types found in the archive (8 reciprocal, 9 other specific-capacity errors, 1 drawdown digit error, 2 cement errors)
idx = rng.permutation(len(P))
for k in idx[:8]: P.loc[k, 'qs'] = round(P.s[k] / P.Q[k], 2)
for k in idx[8:17]: P.loc[k, 'qs'] = round(P.qs[k] * rng.choice([0.4, 0.6, 1.6, 2.5]), 2)
k = idx[17]; P.loc[k, 's'] = P.s[k] * 10
for k in idx[18:20]: P.loc[k, 'cem'] = P.top[k] + 20
P['hd'] = P.hs + P.s
P['name'] = [f'S{i + 1:02d}' for i in range(len(P))]
out = pd.DataFrame({'id': range(1, len(P) + 1), 'name': P.name, 'hs': P.hs, 'hd': P.hd, 'Q': P.Q, 's': P.s, 'qs_reported': P.qs,
                    'qs_calc': np.round(P.Q / P.s, 3), 'screen_top': P.top, 'screen_bottom': P.bot, 'screen_len': P.len, 'T': '', 'k': '',
                    'pump': P.pump, 'pump_depth': P.depth, 'cement_depth': P.cem, 'note': ''})
out.to_csv(os.path.join(OUT, 'synthetic_passports.csv'), sep=';', index=False)
pd.DataFrame({'id': out.id, 'seq': '', 'year': rng.integers(1965, 2025, len(P)), 'well_no': P.well_no, 'settlement_on_scan': '',
              'lat': P.lat, 'lon': P.lon, 'note': 'synthetic'}).to_csv(os.path.join(OUT, 'synthetic_ids.csv'), index=False)
print('rows', len(out))
