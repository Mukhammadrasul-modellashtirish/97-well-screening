"""Round-2 evaluation for the passport paper.

1. Controlled synthetic error injection (ground truth independent of the rules).
2. Baselines: Tukey, two-sided z, modified z (log), FastMCD robust Mahalanobis, learned-constraint regression.
3. Threshold sensitivity table for tau, Delta_min and H_del.
Usage: python evaluate_v2.py <passports.csv> <out_dir>
"""
import sys, os, json, importlib.util
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('pc', os.path.join(HERE, 'passport_check.py'))
pc = importlib.util.module_from_spec(spec); spec.loader.exec_module(pc)
PASS, OUT = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(2026)
CHI2_3_99, CHI2_3_975 = 11.345, 9.348

# ---------- detectors (all act on Q, s, q_rep) ----------
def tukey(q):
    a, b = np.percentile(q, [25, 75]); return (q < a - 1.5 * (b - a)) | (q > b + 1.5 * (b - a))
def zscore(q):
    return np.abs((q - q.mean()) / q.std(ddof=1)) > 3          # two-sided
def modz(q):
    l = np.log(q); md = np.median(l); mad = np.median(np.abs(l - md))
    return np.abs(0.6745 * (l - md) / mad) > 3.5                # two-sided
def fastmcd(X, n_start=300, seed=0):
    """Minimum covariance determinant (Rousseeuw & Van Driessen) with C-steps and reweighting."""
    r = np.random.default_rng(seed); n, p = X.shape; h = (n + p + 1) // 2
    best = (np.inf, None, None)
    for _ in range(n_start):
        idx = r.choice(n, p + 1, replace=False)
        mu, C = X[idx].mean(0), np.cov(X[idx].T) + 1e-9 * np.eye(p)
        for _ in range(20):
            d2 = np.einsum('ij,jk,ik->i', X - mu, np.linalg.pinv(C), X - mu)
            H = np.argsort(d2)[:h]
            mu_n, C_n = X[H].mean(0), np.cov(X[H].T) + 1e-9 * np.eye(p)
            if np.allclose(mu_n, mu) and np.allclose(C_n, C):
                break
            mu, C = mu_n, C_n
        det = np.linalg.det(C)
        if det < best[0]:
            best = (det, mu, C)
    _, mu, C = best
    d2 = np.einsum('ij,jk,ik->i', X - mu, np.linalg.inv(C), X - mu)
    C = C * np.median(d2) / 2.366                                 # consistency factor (chi2_3 median)
    d2 = np.einsum('ij,jk,ik->i', X - mu, np.linalg.inv(C), X - mu)
    keep = d2 <= CHI2_3_975                                       # reweighting step
    mu, C = X[keep].mean(0), np.cov(X[keep].T)
    return np.einsum('ij,jk,ik->i', X - mu, np.linalg.inv(C), X - mu)
def mcd_flag(Q, s, q):
    return fastmcd(np.log(np.c_[Q, s, q])) > CHI2_3_99
def learned(Q, s, q):
    """Learned-constraint baseline: robust (Huber-IRLS) regression log q = a + b log Q + c log s, flag |resid| > 3 MAD."""
    X = np.c_[np.ones_like(Q), np.log(Q), np.log(s)]; y = np.log(q); w = np.ones_like(y)
    for _ in range(50):
        beta = np.linalg.lstsq(X * w[:, None] ** .5, y * w ** .5, rcond=None)[0]
        res = y - X @ beta; sc = 1.4826 * np.median(np.abs(res - np.median(res))) + 1e-12
        u = np.abs(res) / (1.345 * sc); w = np.where(u <= 1, 1, 1 / u)
    return np.abs(res - np.median(res)) > 3 * sc, beta
def rule_r1(Q, s, q, tau=0.15):
    return np.abs(q - Q / s) / (Q / s) > tau
DET = {'Tukey fences': lambda Q, s, q: tukey(q), 'Two-sided z-score': lambda Q, s, q: zscore(q),
       'Modified z (log)': lambda Q, s, q: modz(q), 'MCD Mahalanobis': mcd_flag,
       'Learned constraint': lambda Q, s, q: learned(Q, s, q)[0], 'Rule R1': rule_r1}

# ---------- data ----------
df = pc.load(PASS)
r, _ = pc.rules(df)
ok = df.s.notna() & (df.s > 0) & df.Q.notna() & df.qs_rep.notna() & ~r.R4_level_below_screen
base = df[ok & ~r.R1_spec_capacity][['Q', 's']].to_numpy(float)
real = df[ok][['Q', 's', 'qs_rep']].to_numpy(float); truth_real = r.R1_spec_capacity[ok].to_numpy()

# real-data detector table (R1 as reference, kept for comparability with round 1)
real_tab = {}
for k, f in DET.items():
    fl = f(real[:, 0], real[:, 1], real[:, 2])
    real_tab[k] = dict(flagged=int(fl.sum()), hits=int((fl & truth_real).sum()))

# ---------- synthetic error injection ----------
def transpose(v):
    s_ = f'{int(round(v))}'
    return float(s_[::-1]) if len(s_) > 1 and s_[::-1] != s_ and s_[-1] != '0' else v * 10
ERR = ['reciprocal', 'decimal shift', 'transposed drawdown', 'unit error in Q', 'consistent scaling']
def inject(n=97, rate=0.2):
    i = rng.integers(0, len(base), n); Q, s = base[i, 0].copy(), base[i, 1].copy()
    q = np.round(Q / s, 2)
    q = np.maximum(q * (1 + rng.uniform(-0.05, 0.05, n)), 0.01)       # benign rounding / transcription noise
    typ = np.array([''] * n, dtype=object)
    sel = rng.random(n) < rate
    for j in np.where(sel)[0]:
        t = ERR[rng.integers(0, len(ERR))]; typ[j] = t
        if t == 'reciprocal': q[j] = round(s[j] / Q[j], 2)
        elif t == 'decimal shift': q[j] = q[j] * (10 if rng.random() < .5 else .1)
        elif t == 'transposed drawdown': s[j] = transpose(s[j])
        elif t == 'unit error in Q': Q[j] = Q[j] * 3.6
        elif t == 'consistent scaling': Q[j] *= 10; q[j] *= 10            # undetectable by an identity
    return Q, s, q, typ
B = 300
stats = {k: {'tp': [], 'fp': [], 'fn': []} for k in DET}
by_type = {k: {t: [0, 0] for t in ERR} for k in DET}
for b in range(B):
    Q, s, q, typ = inject()
    truth = typ != ''
    for k, f in DET.items():
        fl = f(Q, s, q)
        stats[k]['tp'].append(int((fl & truth).sum())); stats[k]['fp'].append(int((fl & ~truth).sum())); stats[k]['fn'].append(int((~fl & truth).sum()))
        for t in ERR:
            m_ = typ == t; by_type[k][t][0] += int((fl & m_).sum()); by_type[k][t][1] += int(m_.sum())
def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 50)), float(np.percentile(a, 97.5))]
synth = {}
for k in DET:
    tp, fp, fn = (np.array(stats[k][x], float) for x in ('tp', 'fp', 'fn'))
    prec = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), np.nan); rec = tp / np.maximum(tp + fn, 1)
    synth[k] = dict(no_flag_replicates=int((tp + fp == 0).sum()), precision=ci(prec[~np.isnan(prec)]) if (~np.isnan(prec)).any() else None, recall=ci(rec),
                    recall_by_type={t: by_type[k][t][0] / max(by_type[k][t][1], 1) for t in ERR})

# ---------- threshold sensitivity ----------
sens = {'tau': {}, 'dmin': {}, 'hdel': {}}
for tau in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
    pc.TOL_QS = tau; rr, _ = pc.rules(df); sens['tau'][tau] = int(rr.R1_spec_capacity.sum())
pc.TOL_QS = 0.15
for dm in (1.0, 3.0, 5.0, 10.0):
    pc.MIN_SUBM = dm; rr, _ = pc.rules(df); sens['dmin'][dm] = int(rr.R6_submergence.sum())
pc.MIN_SUBM = 3.0
for hd_ in (20.0, 25.0, 28.0, 30.0, 35.0):
    pc.H_DELIVERY = hd_; rr, _ = pc.rules(df); sens['hdel'][hd_] = int(rr.R9_head_reserve.sum())
pc.H_DELIVERY = 28.0

res = dict(real=real_tab, synth=synth, sens=sens, B=B, error_rate=0.2, error_types=ERR,
           learned_coef=[float(x) for x in learned(real[:, 0], real[:, 1], real[:, 2])[1]])
json.dump(res, open(os.path.join(OUT, 'evaluation_v2.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
