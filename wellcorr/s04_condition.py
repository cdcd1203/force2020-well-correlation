"""Step 4：曲線條件化（Log Conditioning）

不同井、年代、服務公司的 GR 刻度不同，直接比較會誤判。
做法：在「所有井都有的同一段地層」計算 P5 / P95，線性對應到各井平均值（百分位數正規化）。
之後再平滑並重取樣成等間距，供自動對比使用。
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def common_units(wells, col, exclude_first=True):
    """所有井共有的地層單元（依深度排序）。最上面一個常因未從頂部測井而被截斷，預設排除。"""
    sets = [set(w[col].dropna().unique()) for w in wells.values()]
    common = set.intersection(*sets)
    depth = {u: np.mean([w.loc[w[col] == u, 'TVDSS'].min() for w in wells.values()]) for u in common}
    units = sorted(common, key=depth.get)
    return units[1:] if exclude_first and len(units) > 1 else units


def normalize_gr(wells, col, ref_units, src='GR_QC'):
    """回傳 (新的 wells, 正規化參數表)。結果寫在 GR_N 欄位。"""
    pct = {}
    for n, w in wells.items():
        m = w[col].isin(ref_units)
        pct[n] = np.nanpercentile(w.loc[m, src], [5, 95])
    ref5 = np.mean([v[0] for v in pct.values()])
    ref95 = np.mean([v[1] for v in pct.values()])
    out = {}
    for n, w in wells.items():
        w = w.copy()
        p5, p95 = pct[n]
        w['GR_N'] = ref5 + (w[src] - p5) * (ref95 - ref5) / (p95 - p5)
        out[n] = w
    table = pd.DataFrame(pct, index=['P5', 'P95']).T
    table['gain'] = (ref95 - ref5) / (table['P95'] - table['P5'])
    table.attrs.update(ref5=ref5, ref95=ref95)
    return out, table


def resample(w, col, step=1.0, smooth=1.0, depth='TVDSS'):
    """平滑後重取樣到等間距深度。回傳 (深度, 數值)。"""
    s = w[[depth, col]].dropna().sort_values(depth).drop_duplicates(depth)
    dz = np.median(np.diff(s[depth].values))
    win = max(1, int(round(smooth / dz)))
    v = s[col].rolling(win, center=True, min_periods=1).mean().values
    z = s[depth].values
    grid = np.arange(np.ceil(z[0] / step) * step, z[-1], step)
    return grid, np.interp(grid, z, v)


def plot_normalization(wells, col, ref_units, src='GR_QC'):
    fig, axs = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
    bins = np.arange(0, 200, 2)
    for n, w in wells.items():
        m = w[col].isin(ref_units)
        axs[0].hist(w.loc[m, src].dropna(), bins=bins, histtype='step', density=True, label=n)
        axs[1].hist(w.loc[m, 'GR_N'].dropna(), bins=bins, histtype='step', density=True, label=n)
    axs[0].set_title(f'{src} before normalization (reference interval)')
    axs[1].set_title('GR_N after normalization')
    for a in axs:
        a.set_xlabel('API')
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    return fig
