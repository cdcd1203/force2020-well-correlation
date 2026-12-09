"""Step 8：細部對比（Detailed Correlation）

在框架（兩個有把握的區域標誌層）內，用曲線形態相似度做細部對比：
- 交互相關（cross-correlation）：整段平移，假設厚度不變 → 適合找大致位移
- DTW（動態時間校正）：允許局部拉伸／壓縮 → 處理厚度橫向變化
並且模仿實務流程：從標準井出發，一口接一口向兩側傳遞（type well → neighbours）。
"""
import numpy as np
import matplotlib.pyplot as plt

from .common import darken, unit_color
from .s04_condition import resample


def choose_anchors(units):
    """框架標誌層：共有單元中最淺與最深的頂界。"""
    if len(units) < 3:
        raise ValueError(f'共有地層單元只有 {list(units)}，至少要 3 個（上、下框架 + 中間待對比）。'
                         '請換一組井（cfg.wells）或降低對比單元層級。')
    return units[0], units[-1]


def xcorr_shift(zA, gA, zB, gB, center, half=100, maxlag=300, step=1.0):
    m = (zA >= center - half) & (zA < center + half)
    seg, zs = gA[m], zA[m]
    lags = np.arange(-maxlag, maxlag + step, step)
    r = []
    for L in lags:
        vb = np.interp(zs + L, zB, gB, left=np.nan, right=np.nan)
        ok = ~np.isnan(vb)
        r.append(np.corrcoef(seg[ok], vb[ok])[0, 1] if ok.sum() > 0.8 * len(seg) else np.nan)
    r = np.array(r)
    return lags[np.nanargmax(r)], lags, r


def dtw(a, b, band_frac=None):
    """經典 DTW，回傳 (路徑 [(i, j)...], 成本矩陣)。band_frac 為 Sakoe-Chiba 帶寬比例。"""
    n, m = len(a), len(b)
    cost = np.abs(a[:, None] - b[None, :])
    band = None if band_frac is None else max(10, int(band_frac * max(n, m)))
    INF = float('inf')
    prev = [0.0] + [INF] * m
    rows = [prev]
    for i in range(1, n + 1):
        ci = cost[i - 1].tolist()
        cur = [INF] * (m + 1)
        if band is None:
            j0, j1 = 1, m
        else:
            c = i * m / n
            j0, j1 = max(1, int(c - band)), min(m, int(c + band) + 1)
        for j in range(j0, j1 + 1):
            best = prev[j - 1]
            if prev[j] < best: best = prev[j]
            if cur[j - 1] < best: best = cur[j - 1]
            cur[j] = ci[j - 1] + best
        rows.append(cur); prev = cur
    D = np.array(rows)
    if not np.isfinite(D[n, m]):                       # 帶寬太窄時改用完整搜尋
        return dtw(a, b, None)
    i, j, path = n, m, [(n - 1, m - 1)]
    while i > 1 or j > 1:
        _, i, j = min((D[i-1, j-1], i-1, j-1), (D[i-1, j], i-1, j), (D[i, j-1], i, j-1))
        path.append((i - 1, j - 1))
    return np.array(path[::-1]), cost


def dtw_pair(wA, wB, picksA, anchorsB, upper, lower, cfg, col='GR_N'):
    """以 A 井的頂界，透過 DTW 預測 B 井的頂界。B 井只需要兩個框架標誌層的深度。"""
    zA, gA = resample(wA, col, cfg.step_m, cfg.smooth_m)
    zB, gB = resample(wB, col, cfg.step_m, cfg.smooth_m)
    mA = (zA >= picksA[upper]) & (zA <= picksA[lower])
    mB = (zB >= anchorsB[upper]) & (zB <= anchorsB[lower])
    za, a, zb, b = zA[mA], gA[mA], zB[mB], gB[mB]
    a_z = (a - a.mean()) / a.std()
    b_z = (b - b.mean()) / b.std()
    path, cost = dtw(a_z, b_z, cfg.dtw_band_frac)
    pred = {upper: anchorsB[upper], lower: anchorsB[lower]}
    for u, z in picksA.items():
        if picksA[upper] < z < picksA[lower]:
            ia = int(np.argmin(np.abs(za - z)))
            pred[u] = float(zb[path[path[:, 0] == ia, 1]].mean())
    return dict(pred=pred, path=path, cost=cost, za=za, zb=zb, a=a_z, b=b_z, picksA=picksA)


def propagate(wells, order, type_well, type_picks, anchors, upper, lower, cfg):
    """由標準井向兩側逐井傳遞頂界。回傳 (picks, pairs)。"""
    picks = {type_well: {u: z for u, z in type_picks.items()
                         if type_picks[upper] <= z <= type_picks[lower]}}
    pairs = {}
    k0 = order.index(type_well)
    for step in (1, -1):
        prev, k = type_well, k0 + step
        while 0 <= k < len(order):
            n = order[k]
            res = dtw_pair(wells[prev], wells[n], picks[prev], anchors[n], upper, lower, cfg)
            picks[n] = res['pred']
            pairs[(prev, n)] = res
            prev, k = n, k + step
    return picks, pairs


def plot_dtw_pair(res, nameA, nameB, ref_picks_B=None):
    za, zb, a, b, path = res['za'], res['zb'], res['a'], res['b'], res['path']
    fig, axs = plt.subplots(1, 2, figsize=(15, 9), gridspec_kw={'width_ratios': [1, 1.2]})
    ax = axs[0]
    ax.imshow(res['cost'], aspect='auto', cmap='viridis', extent=[zb[0], zb[-1], za[-1], za[0]])
    ax.plot(zb[path[:, 1]], za[path[:, 0]], 'r', lw=1.2, label='DTW path')
    ax.set_xlabel(f'{nameB} TVDSS (m)'); ax.set_ylabel(f'{nameA} TVDSS (m)')
    ax.set_title('Cost matrix (dark = similar) and warping path'); ax.legend()

    ax = axs[1]
    na, nb = np.clip((a + 2.5) / 5, 0, 1), np.clip((b + 2.5) / 5, 0, 1)
    ax.plot(na, za, 'k', lw=0.6); ax.plot(2 + nb, zb, 'k', lw=0.6)
    for ia, jb in path[::15]:
        ax.plot([1, 2], [za[ia], zb[jb]], color='gray', lw=0.4, alpha=0.6)
    for u, z in res['picksA'].items():
        if u not in res['pred']:
            continue
        c = darken(unit_color(u))
        ax.plot([0, 1], [z, z], color=c, lw=2)
        ax.plot([2, 3], [res['pred'][u]] * 2, 'r--', lw=1.5)
        if ref_picks_B and u in ref_picks_B:
            ax.plot([2, 3], [ref_picks_B[u]] * 2, color=c, lw=2, alpha=0.7)
        ax.text(3.05, res['pred'][u], u, fontsize=8, va='center')
    ax.invert_yaxis(); ax.set_xlim(-0.1, 4.2)
    ax.set_xticks([0.5, 2.5]); ax.set_xticklabels([nameA, nameB]); ax.set_ylabel('TVDSS (m)')
    ax.set_title('Tie lines (gray), source / reference tops (solid), DTW tops (red dashed)')
    fig.tight_layout()
    return fig
