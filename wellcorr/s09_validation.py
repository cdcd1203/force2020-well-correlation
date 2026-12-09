"""Step 9：對比品質檢核（Correlation QC）

對比完成不代表正確，地質師會用三種方式檢查：
1. 誤差（mistie）：與參考分層（NPD）或其他資料（震測、生物地層）比較
2. 厚度合理性：相鄰井厚度突變、地層缺失 → 可能是斷層、不整合、尖滅，或是對比錯誤
3. 閉合檢查（loop tie）：A→B→C 的結果應與 A→C 直接對比一致；不一致代表誤差在累積
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .common import darken, order_units, unit_color
from .s08_autocorr import dtw_pair


def mistie_table(picks, ref_picks):
    units = order_units(picks)
    t = pd.DataFrame({n: {u: p[u] - ref_picks[n][u] for u in p if u in ref_picks.get(n, {})}
                      for n, p in picks.items()})
    return t.reindex(units)[[n for n in ref_picks if n in t]]


def thickness(picks, units):
    """單元厚度 = 下一個頂界 − 本頂界（等時厚度 isochore，TVT）。"""
    rows = {}
    for n, p in picks.items():
        us = [u for u in units if u in p]
        rows[n] = {u: p[nxt] - p[u] for u, nxt in zip(us[:-1], us[1:])}
    return pd.DataFrame(rows).reindex(units[:-1])


def thickness_flags(thick, cfg):
    flags = []
    cols = list(thick.columns)
    for u, row in thick.iterrows():
        for a, b in zip(cols[:-1], cols[1:]):
            ta, tb = row[a], row[b]
            if np.isnan(ta) or np.isnan(tb):
                flags.append((u, a, b, ta, tb, np.nan, '單元缺失：斷層斷失／不整合／尖滅？'))
            elif max(ta, tb) > 0 and abs(tb - ta) / max(ta, tb) > cfg.thick_change_flag:
                flags.append((u, a, b, ta, tb, (tb - ta) / ta, '厚度突變：請複查對比或斷層'))
    return pd.DataFrame(flags, columns=['UNIT', 'well_a', 'well_b', 'thick_a', 'thick_b', 'change', 'note'])


def loop_tie(wells, order, ref_picks, upper, lower, cfg):
    """對每組相鄰三口井 A,B,C：比較 A→B→C 與 A→C 的預測差異。"""
    rows = []
    for A, B, C in zip(order[:-2], order[1:-1], order[2:]):
        srcA = {u: z for u, z in ref_picks[A].items() if ref_picks[A][upper] <= z <= ref_picks[A][lower]}
        anchors = {n: {upper: ref_picks[n][upper], lower: ref_picks[n][lower]} for n in (B, C)}
        ab = dtw_pair(wells[A], wells[B], srcA, anchors[B], upper, lower, cfg)['pred']
        abc = dtw_pair(wells[B], wells[C], ab, anchors[C], upper, lower, cfg)['pred']
        ac = dtw_pair(wells[A], wells[C], srcA, anchors[C], upper, lower, cfg)['pred']
        for u in abc:
            if u in ac and u not in (upper, lower):
                rows.append({'loop': f'{A}>{B}>{C}', 'UNIT': u,
                             'chain_A>B>C': abc[u], 'direct_A>C': ac[u], 'closure_m': abc[u] - ac[u]})
    return pd.DataFrame(rows)


def plot_mistie(mt):
    fig, ax = plt.subplots(figsize=(1.6 * mt.shape[1] + 4, 0.5 * mt.shape[0] + 2))
    v = np.nanmax(np.abs(mt.values)) if np.isfinite(mt.values).any() else 1
    im = ax.imshow(mt.values.astype(float), cmap='RdBu_r', vmin=-max(v, 1), vmax=max(v, 1), aspect='auto')
    for (i, j), val in np.ndenumerate(mt.values):
        if np.isfinite(val):
            ax.text(j, i, f'{val:+.1f}', ha='center', va='center', fontsize=8)
    ax.set_xticks(range(mt.shape[1])); ax.set_xticklabels(mt.columns, rotation=30)
    ax.set_yticks(range(mt.shape[0])); ax.set_yticklabels(mt.index)
    fig.colorbar(im, ax=ax, label='pick - reference (m)')
    ax.set_title('Step 9 Mistie vs reference tops')
    fig.tight_layout()
    return fig


def plot_thickness(thick):
    fig, ax = plt.subplots(figsize=(11, 5))
    for u, row in thick.iterrows():
        ax.plot(range(len(row)), row.values, 'o-', color=darken(unit_color(u), 0.8), label=u)
    ax.set_xticks(range(thick.shape[1])); ax.set_xticklabels(thick.columns)
    ax.set_ylabel('Isochore thickness (m)'); ax.set_xlabel('Well (section order)')
    ax.set_title('Step 9 Unit thickness along the section')
    ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=8)
    fig.tight_layout()
    return fig
