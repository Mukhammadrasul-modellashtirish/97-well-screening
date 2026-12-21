"""Rule-based validation and pump-well compatibility screening of borehole passports.

Usage: python passport_check.py <passports.csv> <out_dir>
Input columns (semicolon separated, one row per passport):
  id; name; hs; hd; Q; s; qs_reported; qs_calc; screen_top; screen_bottom; screen_len;
  T; k; pump; pump_depth; cement_depth; note
Only the primary fields (hs, hd, Q, s, screens, pump, depths, qs_reported) are used;
derived columns of the source file are ignored and recomputed.
"""
import sys, os, json, re
import numpy as np
import pandas as pd

TOL_QS = 0.15        # relative tolerance for specific-capacity identity
TOL_LEN = 0.5        # m, tolerance for level / screen-length balances
MIN_SUBM = 3.0       # m, minimum pump submergence below dynamic level
H_DELIVERY = 28.0    # m, tank-inlet height above ground measured at a typical elevated tank (28.24 m), rounded
LOGAN = 1.22         # T = 1.22 Q/s  (Q in m3/d, s in m, T in m2/d)

def load(path):
    raw = pd.read_csv(path, sep=';', dtype=str).fillna('')
    c = raw.columns
    df = pd.DataFrame({
        'rec': [f'P{i+1:02d}' for i in range(len(raw))],
        'hs': pd.to_numeric(raw[c[2]], errors='coerce'),
        'hd': pd.to_numeric(raw[c[3]], errors='coerce'),
        'Q': pd.to_numeric(raw[c[4]], errors='coerce'),
        's': pd.to_numeric(raw[c[5]], errors='coerce'),
        'qs_rep': pd.to_numeric(raw[c[6]], errors='coerce'),
        'top': pd.to_numeric(raw[c[8]], errors='coerce'),
        'bot': pd.to_numeric(raw[c[9]], errors='coerce'),
        'len': pd.to_numeric(raw[c[10]], errors='coerce'),
        'pump': raw[c[13]].str.strip(),
        'depth': pd.to_numeric(raw[c[14]], errors='coerce'),
        'cem': pd.to_numeric(raw[c[15]], errors='coerce'),
    })
    # pump designation "ETsV d-Q-H": nominal flow Q (m3/h) and head H (m)
    m = df.pump.str.extract(r'(\d+)-(\d+)-(\d+)')
    df['Qn'] = pd.to_numeric(m[1], errors='coerce') / 3.6      # l/s
    df['Hn'] = pd.to_numeric(m[2], errors='coerce')            # m
    df['equipped'] = df.Qn.notna()
    return df

def link_records(df):
    """Group passports that describe the same borehole (identical hydraulic signature)."""
    key = df[['hs', 'hd', 'Q', 's', 'top', 'bot']].astype(str).agg('|'.join, axis=1)
    codes = {k: f'U{i+1:02d}' for i, k in enumerate(dict.fromkeys(key))}
    df['well'] = key.map(codes)
    # near-duplicates: same well except one primary field -> probable transcription error
    prim = ['hs', 'hd', 'Q', 's', 'top', 'bot']
    first = df.drop_duplicates('well')
    near = []
    for i, a in first.iterrows():
        for j, b in first.iterrows():
            if j <= i:
                continue
            diff = [f for f in prim if a[f] != b[f]]
            if len(diff) == 1 or (set(diff) == {'hd', 's'} and a.hs == b.hs and a.Q == b.Q):
                near.append((a.well, b.well, '+'.join(diff)))
    # conflicting pump entries for one well
    conf = []
    for w, g in df[df.equipped].groupby('well'):
        if g.pump.nunique() > 1 or g.depth.nunique() > 1:
            conf.append(w)
    return near, conf

def rules(df):
    r = pd.DataFrame(index=df.index)
    bad_in = ~(df.Q > 0) | ~(df.s > 0) | ~(df.qs_rep > 0)          # missing, zero or negative inputs
    r['R0_invalid_input'] = bad_in
    qs_calc = (df.Q / df.s).where(~bad_in)
    r['R1_spec_capacity'] = (df.qs_rep - qs_calc).abs() / qs_calc > TOL_QS
    r['R1_reciprocal'] = r.R1_spec_capacity & ((df.qs_rep - df.s / df.Q).abs() / (df.s / df.Q) <= TOL_QS)
    r['R2_level_balance'] = ((df.hd - df.hs) - df.s).abs() > TOL_LEN
    r['R3_screen_length'] = ((df.bot - df.top) - df.len).abs() > TOL_LEN
    r['R4_level_below_screen'] = df.hd > df.bot
    r['R5_cement_below_screen_top'] = df.cem > df.top
    eq = df.equipped
    r['R6_submergence'] = eq & ((df.depth - df.hd) < MIN_SUBM)
    r['R7_pump_in_screen'] = eq & (df.depth > df.top)
    r['R8_pump_exceeds_yield'] = eq & (df.Qn > df.Q)
    r['R9_head_reserve'] = eq & ((df.Hn - df.hd) < H_DELIVERY)
    if 'wn' in df:                                                 # identical test data under different well numbers
        r['R10_copied_test_data'] = df.groupby('sig').wn.transform('nunique') > 1
    return r, qs_calc

def detectors(x, truth):
    """Classical univariate / multivariate outlier tests on the reported specific capacity."""
    out = {}
    q1, q3 = np.percentile(x, [25, 75])
    out['Tukey IQR (1.5)'] = (x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))
    z = (x - x.mean()) / x.std(ddof=1)
    out['z-score (|z|>3)'] = np.abs(z) > 3
    lx = np.log(x)
    med = np.median(lx); mad = np.median(np.abs(lx - med))
    out['Modified z, log (>3.5)'] = np.abs(0.6745 * (lx - med) / mad) > 3.5
    return {k: dict(flagged=int(v.sum()), tp=int((v & truth).sum()),
                    recall=float((v & truth).sum() / truth.sum()),
                    precision=float((v & truth).sum() / v.sum()) if v.sum() else float('nan'))
            for k, v in out.items()}

def mahalanobis_flags(df, truth, alpha_chi2=9.21):
    """Robust (median/MAD-scaled) Mahalanobis distance on log(Q), log(s), log(qs_rep)."""
    X = np.log(df[['Q', 's', 'qs_rep']].to_numpy(float))
    med = np.median(X, 0); mad = np.median(np.abs(X - med), 0) / 0.6745
    Z = (X - med) / mad
    C = np.cov(Z.T)
    d2 = np.einsum('ij,jk,ik->i', Z, np.linalg.inv(C), Z)
    v = d2 > 11.34   # chi2(3) 0.99
    return dict(flagged=int(v.sum()), tp=int((v & truth).sum()),
                recall=float((v & truth).sum() / truth.sum()),
                precision=float((v & truth).sum() / v.sum()) if v.sum() else float('nan'))

def robust(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return dict(n=int(x.size), q1=float(q1), med=float(med), q3=float(q3), min=float(x.min()), max=float(x.max()))

def attach_ids(df, ids_path):
    """Borehole identity read from the scanned passports: well number plus coordinates."""
    ids = pd.read_csv(ids_path, dtype=str)
    wn = ids.well_no.str.replace('?', '', regex=False).str.upper()
    loc = (ids.lat.fillna('') + ids.lon.fillna('')).str.replace(r'[^0-9.]', '', regex=True)
    df = df.copy()
    df['wn'] = wn.values
    df['bore'] = (wn + '|' + loc).values
    df['year'] = pd.to_numeric(ids.year, errors='coerce').values
    return df

def main(path, out, ids_path=None):
    os.makedirs(out, exist_ok=True)
    df = load(path)
    near, conf = link_records(df)
    df['sig'] = df['well']
    if ids_path:
        df = attach_ids(df, ids_path)
        df['well'] = df['bore']
    r, qs_calc = rules(df)
    df['qs_calc'] = qs_calc
    flags = r.drop(columns=['R1_reciprocal'])
    df['n_flags'] = flags.sum(axis=1)
    S = {'records': len(df), 'wells': int(df.well.nunique()), 'signatures': int(df.sig.nunique()),
         'equipped_records': int(df.equipped.sum()),
         'equipped_wells': int(df[df.equipped].well.nunique()),
         'near_duplicates': near, 'pump_conflicts': conf,
         'rule_counts_records': {k: int(v.sum()) for k, v in r.items()},
         'rule_counts_wells': {k: int(df[v].well.nunique()) for k, v in r.items()},
         'records_any_flag': int((df.n_flags > 0).sum()),
         'wells_any_flag': int(df[df.n_flags > 0].well.nunique())}
    # data-quality rules only (R1-R5)
    dq = r[['R1_spec_capacity', 'R2_level_balance', 'R3_screen_length', 'R4_level_below_screen', 'R5_cement_below_screen_top']].any(axis=1)
    S['records_dq_flag'] = int(dq.sum()); S['wells_dq_flag'] = int(df[dq].well.nunique())
    eqf = r[['R6_submergence', 'R8_pump_exceeds_yield', 'R9_head_reserve']].any(axis=1)
    S['records_pump_flag'] = int(eqf.sum()); S['wells_pump_flag'] = int(df[eqf].well.nunique())

    # comparison with statistical detectors (record level, valid s only)
    ok = df.s.notna() & df.qs_rep.notna()
    truth = r.R1_spec_capacity[ok].to_numpy()
    S['detectors'] = detectors(df.qs_rep[ok].to_numpy(float), truth)
    S['detectors']['Robust Mahalanobis (χ², 0.99)'] = mahalanobis_flags(df[ok], truth)
    S['detectors']['Rule R1 (this work)'] = dict(flagged=int(truth.sum()), tp=int(truth.sum()), recall=1.0, precision=1.0)

    # downstream effect: transmissivity and predicted drawdown from reported vs recomputed Q/s
    bad = df[r.R1_spec_capacity & ~r.R4_level_below_screen].copy()
    bad['T_rep'] = LOGAN * bad.qs_rep * 86.4
    bad['T_cal'] = LOGAN * bad.qs_calc * 86.4
    bad['T_ratio'] = bad.T_rep / bad.T_cal
    bad['s_pred'] = bad.Q / bad.qs_rep
    bad['s_err'] = bad.s_pred - bad.s
    S['impact'] = dict(T_ratio=robust(bad.T_ratio), T_ratio_min=float(bad.T_ratio.min()), T_ratio_max=float(bad.T_ratio.max()),
                       s_err_abs=robust(bad.s_err.abs()), s_err_max=float(bad.s_err.abs().max()))

    # corrected database at well level
    wells = df.sort_values('equipped', ascending=False).drop_duplicates('well').copy()
    wells = wells[~r.loc[wells.index, 'R4_level_below_screen']]
    wells['qs'] = wells.Q / wells.s
    wells['T'] = LOGAN * wells.qs * 86.4
    wells['k'] = wells['T'] / wells['len']
    rep_well = df.drop_duplicates('well')
    S['stats_reported_records'] = {'qs': robust(df.qs_rep), 'T': robust(LOGAN * df.qs_rep * 86.4)}
    S['stats_wells_corrected'] = {f: robust(wells[f]) for f in ['hs', 'hd', 'Q', 's', 'qs', 'T', 'k', 'len']}

    # pump-well screening at well level
    pw = wells[wells.equipped].copy()
    pw['util'] = pw.Qn / pw.Q
    pw['subm'] = pw.depth - pw.hd
    pw['reserve'] = pw.Hn - pw.hd
    S['pump_well'] = dict(n=len(pw), util=robust(pw.util), subm=robust(pw.subm), reserve=robust(pw.reserve),
                          util_lt_05=int((pw.util < 0.5).sum()), util_gt_1=int((pw.util > 1).sum()),
                          subm_lt_3=int((pw.subm < MIN_SUBM).sum()), reserve_lt_hdel=int((pw.reserve < H_DELIVERY).sum()), h_delivery=H_DELIVERY,
                          reserve_gt_80=int((pw.reserve > 80).sum()),
                          models=pw.pump.value_counts().to_dict())
    df.join(r).to_csv(os.path.join(out, 'records_flags.csv'), index=False)
    pw.to_csv(os.path.join(out, 'pump_well.csv'), index=False)
    bad.to_csv(os.path.join(out, 'inconsistent.csv'), index=False)
    json.dump(S, open(os.path.join(out, 'summary.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False, default=str)
    return df, r, wells, pw, S

if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    df, r, wells, pw, S = main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    print(json.dumps(S, indent=1, ensure_ascii=False, default=str))
