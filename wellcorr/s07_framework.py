"""Step 7：建立對比框架（Correlation Framework）

地質師的做法是「先粗後細、由已知到未知」：
1. 選一口 **標準井（type well）**：地層最完整、資料品質最好、最好位在剖面中段
2. 先畫 **構造剖面**（TVDSS）看現今構造與大套地層的對應
3. 再畫 **地層剖面**（以標準層拉平）檢查沉積時的厚度變化與對比是否合理
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from .common import darken, order_units, unit_color


def choose_type_well(wells, picks, qc, cfg):
    names = list(wells)
    mid = (len(names) - 1) / 2
    rows = {}
    for i, n in enumerate(names):
        w = wells[n]
        rows[n] = {'n_units': len(picks[n]),
                   'GR_coverage': w['GR'].notna().mean(),
                   'badhole_%': qc.loc[n, 'badhole_%'],
                   'centrality': 1 - abs(i - mid) / max(mid, 1)}
    t = pd.DataFrame(rows).T.astype(float)
    t['score'] = (t['n_units'] * 10 + t['GR_coverage'] * 5
                  - t['badhole_%'] * 0.2 + t['centrality'] * 5)
    best = cfg.type_well if cfg.type_well in t.index else t['score'].idxmax()   # 指定的井必須在剖面中
    return best, t.sort_values('score', ascending=False)


def plot_section(wells, picks, flatten_on=None, unit_col='GROUP', gr_col='GR_N',
                 gr_range=(0, 150), gr_cut=75, ref_picks=None, type_well=None, title=None, ylim=None):
    """picks = {井: {單元: TVDSS}}。ref_picks 若提供，會以黑色點線畫出參考頂界做比較。"""
    names = list(wells)
    fig, ax = plt.subplots(figsize=(2.2 * len(names) + 4, 11))
    spacing, width = 2.0, 1.0
    lo, hi = gr_range
    gc = (gr_cut - lo) / (hi - lo)
    shifts, dmin, dmax = {}, np.inf, -np.inf
    for i, n in enumerate(names):
        w = wells[n]
        shift = 0.0
        if flatten_on is not None:
            if flatten_on not in picks.get(n, {}):
                print(f'{n}: 沒有 {flatten_on}，略過'); continue
            shift = picks[n][flatten_on]
        shifts[i] = shift
        d = (w['TVDSS'] - shift).values
        x0 = i * spacing
        for u in w[unit_col].dropna().unique():
            ax.fill_betweenx(d, x0, x0 + width, where=(w[unit_col] == u).values,
                             color=unit_color(u), alpha=0.3, lw=0)
        g = ((w[gr_col] - lo) / (hi - lo)).clip(0, 1).values
        ax.fill_betweenx(d, x0 + g, x0 + gc, where=g < gc, color='gold', lw=0)
        ax.plot(x0 + g, d, 'k', lw=0.4)
        ax.plot([x0, x0], [np.nanmin(d), np.nanmax(d)], 'k', lw=0.8)
        label = f'{n}\n(TYPE WELL)' if n == type_well else n
        ax.text(x0 + width / 2, np.nanmin(d), label, ha='center', va='bottom', fontsize=9, fontweight='bold',
                color='darkred' if n == type_well else 'k')
        dmin, dmax = min(dmin, np.nanmin(d)), max(dmax, np.nanmax(d))

    idx = sorted(shifts)
    pk = {i: {u: z - shifts[i] for u, z in picks.get(names[i], {}).items()} for i in idx}
    for u in order_units({names[i]: picks.get(names[i], {}) for i in idx}):
        c = darken(unit_color(u))
        for i in idx:
            if u in pk[i]:
                ax.plot([i * spacing, i * spacing + width], [pk[i][u]] * 2, color=c, lw=1.8)
        for a, b in zip(idx[:-1], idx[1:]):
            if u in pk[a] and u in pk[b]:
                ax.plot([a * spacing + width, b * spacing], [pk[a][u], pk[b][u]], color=c, lw=1.2, ls='--')
    if ref_picks:
        for i in idx:
            for u, z in ref_picks.get(names[i], {}).items():
                ax.plot([i * spacing, i * spacing + width], [z - shifts[i]] * 2, 'k:', lw=1.2)

    ax.set_ylim(ylim if ylim else (dmax + 20, dmin - 100))
    ax.set_xlim(-0.3, (len(names) - 1) * spacing + width + 0.3)
    ax.set_xticks([])
    ylab = 'TVDSS (m)' if flatten_on is None else f'TVDSS relative to top {flatten_on} (m)'
    ax.set_ylabel(ylab)
    units = sorted({u for w in wells.values() for u in w[unit_col].dropna().unique()},
                   key=lambda u: np.mean([w.loc[w[unit_col] == u, 'TVDSS'].min()
                                          for w in wells.values() if (w[unit_col] == u).any()]))
    handles = [Patch(color=unit_color(u), alpha=0.6, label=u) for u in units]
    if ref_picks:
        handles.append(plt.Line2D([], [], color='k', ls=':', label='reference (NPD) tops'))
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=8)
    ax.set_title(title or ('Structural section' if flatten_on is None else f'Stratigraphic section (flattened on {flatten_on})'))
    fig.tight_layout()
    return fig
