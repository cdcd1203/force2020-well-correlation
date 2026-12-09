"""Step 3：深度參考統一（Depth Reference）

跨井對比必須在同一個垂直基準上進行：
- MD（量測深度）沿井身量，斜井的 MD 會比垂深大
- TVDSS（海平面以下真垂深）才可以跨井比較
本步驟由 Z_LOC 建立 TVDSS，並估算井斜角，找出需要特別注意的斜井。
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def get_well(df, name):
    w = df[df['WELL'] == name].sort_values('DEPTH_MD').reset_index(drop=True).copy()
    if 'Z_LOC' in w and w['Z_LOC'].notna().sum() > 10:
        z = w['Z_LOC'] if w['Z_LOC'].median() > 0 else -w['Z_LOC']   # FORCE 的 Z_LOC 為負值
        w['TVDSS'] = z.interpolate(limit_direction='both')
        w['TVD_SRC'] = 'Z_LOC'
    else:
        w['TVDSS'] = w['DEPTH_MD']
        w['TVD_SRC'] = 'MD (no Z_LOC!)'
    return w


def deviation_summary(wells, cfg, step=30.0):
    rows = {}
    for n, w in wells.items():
        md, tv = w['DEPTH_MD'].values, w['TVDSS'].values
        grid = np.arange(md.min(), md.max(), step)
        tvg = np.interp(grid, md, tv)
        incl = np.degrees(np.arccos(np.clip(np.diff(tvg) / step, -1, 1)))
        rows[n] = {'tvd_source': w['TVD_SRC'].iloc[0],
                   'max_incl_deg': incl.max() if len(incl) else np.nan,
                   'mean_incl_deg': incl.mean() if len(incl) else np.nan,
                   'MD_span_m': md.max() - md.min(),
                   'TVD_span_m': tv.max() - tv.min()}
    t = pd.DataFrame(rows).T
    t['MD-TVD_m'] = t['MD_span_m'] - t['TVD_span_m']
    t['deviated'] = t['max_incl_deg'] > cfg.deviated_deg
    return t


def plot_md_tvd(wells):
    fig, ax = plt.subplots(figsize=(6, 6))
    for n, w in wells.items():
        ax.plot(w['DEPTH_MD'], w['TVDSS'], label=n)
    lim = [min(w['TVDSS'].min() for w in wells.values()), max(w['DEPTH_MD'].max() for w in wells.values())]
    ax.plot(lim, lim, 'k:', lw=0.8, label='MD = TVD (vertical)')
    ax.set_xlabel('MD (m)'); ax.set_ylabel('TVDSS (m)'); ax.invert_yaxis()
    ax.set_title('Step 3 MD vs TVDSS'); ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
