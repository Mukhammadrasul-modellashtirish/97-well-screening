import sys, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = sys.argv[1]; FIG = os.path.join(OUT, 'fig'); os.makedirs(FIG, exist_ok=True)
BLUE, ORANGE, AQUA, YELLOW, MAG, GREEN, VIOLET, RED = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647'
TXT, TXT2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 8, 'axes.edgecolor': TXT2, 'axes.labelcolor': TXT,
                     'xtick.color': TXT2, 'ytick.color': TXT2, 'axes.linewidth': 0.6, 'legend.frameon': False})

def style(ax):
    ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)

# ---------- Figure 1: workflow ----------
fig, ax = plt.subplots(figsize=(3.4, 3.9)); ax.set_xlim(0, 10); ax.set_ylim(0.3, 11.1); ax.axis('off')
steps = [
 ('Input', '97 digitised passports: water levels, yield,\ndrawdown, screen, cement, pump, setting depth'),
 ('Step 1', 'Parsing and unit normalisation;\ndecoding of pump designation into Q$_n$, H$_n$'),
 ('Step 2', 'Borehole identity (well number, coordinates);\ntest-data signature, copied-data rule R10'),
 ('Step 3', 'Input check R0 and consistency rules R1–R5\n(identities and geometric constraints)'),
 ('Step 4', 'Pump–well compatibility rules R6–R9\n(submergence, yield, head reserve)'),
 ('Output', 'Corrected well table, derived T and k,\nflag report for field verification'),
]
y = 11.0
for i, (lab, txt) in enumerate(steps):
    col = BLUE if lab.startswith('Step') else TXT2
    ax.add_patch(FancyBboxPatch((0.2, y - 1.45), 9.6, 1.45, boxstyle='round,pad=0.02,rounding_size=0.25', fc='white', ec=col, lw=1.0))
    ax.text(0.55, y - 0.72, lab, ha='left', va='center', fontsize=8, fontweight='bold', color=col)
    ax.text(2.15, y - 0.72, txt, ha='left', va='center', fontsize=7.4, color=TXT)
    if i < len(steps) - 1:
        ax.annotate('', xy=(5, y - 1.85), xytext=(5, y - 1.48), arrowprops=dict(arrowstyle='-|>', color=TXT2, lw=0.9))
    y -= 1.87
fig.savefig(os.path.join(FIG, 'fig1_workflow.png'), dpi=600, bbox_inches='tight'); plt.close(fig)

# ---------- Figure 2: reported vs recomputed specific capacity ----------
d = pd.read_csv(os.path.join(OUT, 'records_flags.csv'))
d = d[~d.R4_level_below_screen]
fig, ax = plt.subplots(figsize=(3.4, 3.0)); style(ax)
x = np.logspace(-1.3, 1.2, 100)
ax.fill_between(x, x * 0.85, x * 1.15, color=GRID, lw=0, label='±15 % tolerance')
ax.plot(x, x, color=TXT2, lw=0.8, label='Reported = recomputed')
ax.plot(x, 1 / x, color=TXT2, lw=0.8, ls='--', label='Reported = s/Q (reciprocal)')
ok = ~d.R1_spec_capacity; rec = d.R1_reciprocal; oth = d.R1_spec_capacity & ~d.R1_reciprocal
ax.scatter(d.qs_calc[ok], d.qs_rep[ok], s=16, c=BLUE, ec='white', lw=0.6, label=f'Consistent, n = {ok.sum()}', zorder=3)
ax.scatter(d.qs_calc[rec], d.qs_rep[rec], s=22, marker='s', c=ORANGE, ec='white', lw=0.6, label=f'Reciprocal entry, n = {rec.sum()}', zorder=4)
ax.scatter(d.qs_calc[oth], d.qs_rep[oth], s=26, marker='^', c=VIOLET, ec='white', lw=0.6, label=f'Other mismatch, n = {oth.sum()}', zorder=4)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.07, 12); ax.set_ylim(0.07, 12)
ax.set_xlabel('Recomputed Q/s, l s$^{-1}$ m$^{-1}$'); ax.set_ylabel('Reported Q/s, l s$^{-1}$ m$^{-1}$')
ax.legend(loc='upper left', fontsize=6.6, handlelength=1.6, frameon=True, facecolor='white', edgecolor='none', framealpha=0.9)
fig.savefig(os.path.join(FIG, 'fig2_capacity.png'), dpi=600, bbox_inches='tight'); plt.close(fig)

# ---------- Figure 3: pump-well compatibility map ----------
p = pd.read_csv(os.path.join(OUT, 'pump_well.csv'))
p['cls'] = np.where(p.subm < 3, 'sub', np.where(p.util > 1, 'yield', np.where(p.reserve < 28, 'head', 'ok')))
g = p.groupby(['util', 'reserve', 'cls']).size().reset_index(name='n')
fig, ax = plt.subplots(figsize=(3.4, 3.0)); style(ax)
spec = {'ok': (BLUE, 'o', 'No flag'), 'yield': (ORANGE, 's', 'R8: Q$_n$ > passport yield'),
        'head': (VIOLET, '^', 'R9: head reserve < 28 m'), 'sub': (RED, 'D', 'R6: submergence < 3 m')}
for k, (c, m, lab) in spec.items():
    s = g[g.cls == k]
    ax.scatter(s.util, s.reserve, s=12 + 9 * s.n, c=c, marker=m, ec='white', lw=0.6, label=f'{lab}, n = {int(s.n.sum())}', zorder=3)
for r in g[g.n >= 3].itertuples():
    ax.annotate(f'n={r.n}', (r.util, r.reserve), xytext=(5, 4), textcoords='offset points', fontsize=6.4, color=TXT)
ax.axvline(1, color=TXT2, lw=0.7, ls='--'); ax.axhline(28, color=TXT2, lw=0.7, ls='--')
ax.set_xscale('log'); ax.set_xlim(0.05, 3.5); ax.set_ylim(0, 140)
ax.set_xticks([0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(['0.1', '0.2', '0.5', '1', '2'])
ax.set_xlabel('Pump nominal flow / passport yield, Q$_n$/Q'); ax.set_ylabel('Head reserve H$_n$ − h$_d$, m')
ax.legend(loc='upper right', fontsize=6.4, handlelength=1.2, markerscale=0.8)
fig.savefig(os.path.join(FIG, 'fig3_pumpwell.png'), dpi=600, bbox_inches='tight'); plt.close(fig)
print('ok')
