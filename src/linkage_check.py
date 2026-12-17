"""Validate hydraulic-signature linkage against well numbers and coordinates read from the passport scans."""
import sys, re, json, itertools
import pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
FL, IDS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
d = pd.read_csv(FL)
d['id'] = d.rec.str[1:].astype(int)
d = d.drop(columns=[c for c in ('wn', 'bore', 'year', 'loc') if c in d.columns])
if 'sig' in d.columns:
    d['well'] = d['sig']                                   # compare the test-data signature with identity
ids = pd.read_csv(IDS, dtype=str)
ids['id'] = ids.id.astype(int)
def dms(x):
    if not isinstance(x, str) or not x.strip():
        return None
    x = x.replace(',', '.')
    if re.fullmatch(r'\d+\.\d+', x):
        return round(float(x), 4)
    m = re.match(r"(\d+)°\s*(\d+)'([\d.]+)", x)
    if not m:
        return None
    a, b, c = map(float, m.groups())
    if b >= 60 or c >= 60:
        return 'invalid'
    return round(a + b / 60 + c / 3600, 4)
ids['la'] = ids.lat.map(dms); ids['lo'] = ids.lon.map(dms)
ids['loc'] = ids.apply(lambda r: f'{r.la},{r.lo}' if isinstance(r.la, float) and isinstance(r.lo, float) else None, axis=1)
ids['wn'] = ids.well_no.str.replace('?', '', regex=False).str.upper()
m = d.merge(ids[['id', 'wn', 'loc', 'year', 'settlement_on_scan']], on='id')
# truth: same borehole if same well number AND same coordinates
pairs = list(itertools.combinations(m.index, 2))
def same_bore(i, j):
    """Same borehole: identical well number and, where both are legible, identical coordinates."""
    a, b = m.loc[i], m.loc[j]
    if a.wn != b.wn:
        return False
    if a['loc'] is None or b['loc'] is None:
        return True
    return a['loc'] == b['loc']
tp = fp = fn = 0
fp_list, fn_list = [], []
for i, j in pairs:
    linked = m.loc[i, 'well'] == m.loc[j, 'well']
    truth = same_bore(i, j)
    if linked and truth: tp += 1
    elif linked and not truth: fp += 1; fp_list.append((int(m.loc[i, 'id']), int(m.loc[j, 'id'])))
    elif truth and not linked: fn += 1; fn_list.append((int(m.loc[i, 'id']), int(m.loc[j, 'id'])))
# boreholes by identity
m['bore'] = m.wn + '|' + m['loc'].fillna('?')
n_bore = m.bore.nunique()
same_no_diff_loc = m.groupby('wn')['loc'].nunique().loc[lambda x: x > 1]
same_loc_diff_no = m.dropna(subset=['loc']).groupby('loc').wn.nunique().loc[lambda x: x > 1]
cross_settlement_loc = m.dropna(subset=['loc']).groupby('loc').settlement_on_scan.nunique().loc[lambda x: x > 1]
yrs = pd.to_numeric(m.year, errors='coerce')
# signature groups that contain more than one borehole = test data copied between boreholes
grp = m.groupby('well').agg(n=('id', 'size'), nb=('wn', 'nunique'))
copied_groups = int((grp.nb > 1).sum()); copied_passports = int(grp.loc[grp.nb > 1, 'n'].sum())
res = dict(
    linked_pairs=tp + fp, true_dup_pairs=tp + fn, tp=tp, fp=fp, fn=fn,
    precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None,
    signature_groups=int(m.well.nunique()), boreholes_by_identity=int(n_bore),
    well_numbers=int(m.wn.nunique()),
    same_number_different_coords=int(len(same_no_diff_loc)), same_coords_different_number=int(len(same_loc_diff_no)),
    same_coords_different_settlement=int(len(cross_settlement_loc)),
    invalid_or_missing_coords=int(m['loc'].isna().sum()),
    year_min=int(yrs.min()), year_median=float(yrs.median()), year_max=int(yrs.max()),
    built_before_1991=int((yrs < 1991).sum()), years_known=int(yrs.notna().sum()),
    copied_groups=copied_groups, copied_passports=copied_passports,
    multi_passport_groups=int((grp.n > 1).sum()),
    fp_pairs=fp_list[:40], fn_pairs=fn_list[:40])
json.dump(res, open(OUT, 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in res.items() if not k.endswith('pairs') or k in ('linked_pairs', 'true_dup_pairs')}, indent=1, ensure_ascii=False))
print('FP', fp_list); print('FN', fn_list)
