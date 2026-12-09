"""Step 5：單井解釋（Single-well Interpretation）

對比前要先「讀懂」每口井：
- Vsh（泥質含量）：由正規化 GR 線性計算，IGR = (GR - GRclean) / (GRshale - GRclean)
- 電相（electrofacies）：依 Vsh 分成砂岩、泥質砂岩、泥岩
- 沉積韻律（log motif）：GR 隨深度的趨勢
    鐘形 Bell   ：向上變細（GR 向上增加）→ 河道、潮道充填
    漏斗形 Funnel：向上變粗（GR 向上減少）→ 三角洲前緣、濱面進積
    箱形 Cylinder：低 GR、無明顯趨勢 → 厚層塊狀砂岩
韻律的疊置樣式（stacking pattern）是層序地層對比的重要依據。
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from .common import LITH, LITH_COL, fill_units, unit_color
from .s04_condition import resample

FACIES = {0: ('Sand', '#ffd700'), 1: ('Shaly sand', '#c8a96e'), 2: ('Shale', '#7f7f7f')}
MOTIFS = {'Bell (fining-up)': '#1f77b4', 'Funnel (coarsening-up)': '#d62728',
          'Cylinder (blocky)': '#ffbf00', 'Serrated / no trend': '#dddddd', 'Shale (no motif)': '#5a5a5a'}


def add_vsh(w, gr_clean, gr_shale, cfg, col='GR_N'):
    w = w.copy()
    w['VSH'] = ((w[col] - gr_clean) / (gr_shale - gr_clean)).clip(0, 1)
    fac = np.where(w['VSH'] < cfg.vsh_sand, 0, np.where(w['VSH'] < cfg.vsh_shale, 1, 2))
    w['EFACIES'] = np.where(w['VSH'].isna(), -1, fac)
    return w


def log_motifs(w, cfg, col='GR_N'):
    """以滑動視窗線性迴歸 GR 對深度的斜率判斷沉積韻律（深度向下為正）。"""
    z, g = resample(w, col, step=1.0, smooth=1.0)
    n = max(3, int(cfg.motif_window_m))
    s, zz = pd.Series(g), pd.Series(z)
    slope = s.rolling(n, center=True).cov(zz) / zz.rolling(n, center=True).var()
    vsh = pd.Series(np.interp(z, w['TVDSS'], w['VSH'].fillna(1.0))).rolling(n, center=True).mean()
    motif = np.full(len(z), 'Serrated / no trend', dtype=object)
    motif[slope < -cfg.motif_slope] = 'Bell (fining-up)'          # GR 隨深度減少 = 向上變細
    motif[slope > cfg.motif_slope] = 'Funnel (coarsening-up)'     # GR 隨深度增加 = 向上變粗
    motif[(np.abs(slope) <= cfg.motif_slope) & (vsh < cfg.vsh_sand)] = 'Cylinder (blocky)'
    motif[(vsh >= cfg.vsh_shale).values] = 'Shale (no motif)'
    return pd.DataFrame({'TVDSS': z, 'slope': slope.values, 'motif': motif})


def facies_summary(wells, col):
    rows = []
    for n, w in wells.items():
        t = w[w['EFACIES'] >= 0].groupby(col)['EFACIES'].value_counts(normalize=True).unstack(fill_value=0)
        t = t.rename(columns={k: v[0] for k, v in FACIES.items()})
        t['WELL'] = n
        rows.append(t.reset_index())
    return pd.concat(rows, ignore_index=True)


def plot_interpretation(w, motifs, cfg, col, ylim=None):
    d = w['TVDSS'].values
    fig, axs = plt.subplots(1, 7, figsize=(17, 11), sharey=True,
                            gridspec_kw={'width_ratios': [0.7, 1.2, 1.0, 0.5, 1.2, 1.2, 0.5]})
    ax = axs[0]
    fill_units(ax, w, d, col)
    s = w.dropna(subset=[col])
    for _, r in s.loc[s[col].ne(s[col].shift())].drop_duplicates(col).iterrows():
        ax.axhline(r['TVDSS'], color='k', lw=0.6)
        ax.text(0.03, r['TVDSS'], str(r[col]).replace(' GP.', ''), fontsize=7, va='top', clip_on=True)
    ax.set_xticks([]); ax.set_xlabel(col); ax.set_ylabel('TVDSS (m)')

    ax = axs[1]
    gr = w['GR_N'].values
    ax.plot(gr, d, 'g', lw=0.6)
    ax.fill_betweenx(d, gr, cfg.gr_cut, where=gr < cfg.gr_cut, color='gold', lw=0)
    ax.fill_betweenx(d, gr, cfg.gr_cut, where=gr >= cfg.gr_cut, color='gray', alpha=0.5, lw=0)
    ax.set_xlim(0, 200); ax.set_xlabel('GR_N (API)')

    ax = axs[2]
    ax.plot(w['VSH'], d, 'k', lw=0.5)
    for k, (nm, c) in FACIES.items():
        ax.fill_betweenx(d, 0, w['VSH'].values, where=(w['EFACIES'] == k).values, color=c, lw=0)
    ax.set_xlim(0, 1); ax.set_xlabel('Vsh / electrofacies')

    ax = axs[3]
    for nm, c in MOTIFS.items():
        ax.fill_betweenx(motifs['TVDSS'], 0, 1, where=(motifs['motif'] == nm).values, color=c, lw=0)
    ax.set_xticks([]); ax.set_xlabel('Motif')

    ax = axs[4]
    for c, colr in [('RDEP', 'red'), ('RMED', 'blue')]:
        if c in w and w[c].notna().any():
            ax.plot(w[c], d, color=colr, lw=0.6, label=c)
    ax.set_xscale('log'); ax.set_xlim(0.2, 200); ax.set_xlabel('Resistivity (ohm.m)')
    if ax.lines: ax.legend(fontsize=7, loc='lower right')

    ax = axs[5]
    if 'RHOB_QC' in w and 'NPHI_QC' in w:
        rhob = w['RHOB_QC'].values
        nphi_x = 1.95 + (0.45 - w['NPHI_QC'].values) / 0.60
        ax.plot(rhob, d, 'r', lw=0.6); ax.plot(nphi_x, d, 'b', lw=0.6)
        ax.fill_betweenx(d, rhob, nphi_x, where=rhob < nphi_x, color='gold', alpha=0.8, lw=0)
        ax.fill_betweenx(d, rhob, nphi_x, where=rhob >= nphi_x, color='gray', alpha=0.4, lw=0)
    ax.set_xlim(1.95, 2.95)
    ax.set_xlabel('RHOB_QC (red) / NPHI_QC (blue)', fontsize=8)

    ax = axs[6]
    present = []
    if LITH_COL in w:
        for code, (nm, c) in LITH.items():
            m = (w[LITH_COL] == code).values
            if m.any():
                ax.fill_betweenx(d, 0, 1, where=m, color=c, lw=0); present.append((nm, c))
    ax.set_xticks([]); ax.set_xlabel('FORCE lith')

    for a in axs[1:6]:
        a.grid(alpha=0.25)
    axs[0].set_ylim(ylim if ylim else (np.nanmax(d), np.nanmin(d)))
    handles = ([Patch(color=c, label=nm) for nm, c in FACIES.values()]
               + [Patch(color=c, label=nm) for nm, c in MOTIFS.items()]
               + [Patch(color=c, label=f'lith: {nm}') for nm, c in present])
    fig.legend(handles=handles, loc='lower center', ncol=6, fontsize=8)
    fig.suptitle(f"Step 5 Single-well interpretation - {w['WELL'].iloc[0]}")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    return fig
