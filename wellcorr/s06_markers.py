"""Step 6：標誌層辨識與標準層選定（Marker Identification & Datum Selection）

好的對比界面要同時符合：
1. 區域分布廣（所有井都有）
2. 測井響應明顯（GR 階變或尖峰，例如白堊頂、熱頁岩）
3. 近似等時面（例如最大海泛面、區域不整合）

本步驟：
- 從 NPD 分層取出參考頂界（reference tops，當作「標準答案」）
- 在 GR 曲線上自動偵測候選標誌層：明顯階變（step）與高 GR 尖峰（peak）
- 檢查各頂界是否對應到測井標誌 → 對應率最高的界面當作拉平標準層（datum）
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from .common import darken, unit_color


def reference_tops(w, col):
    """依深度由淺到深，每個單元第一次出現的深度 = 頂界。"""
    s = w.dropna(subset=[col])
    t = s.loc[s[col].ne(s[col].shift()), [col, 'DEPTH_MD', 'TVDSS']]
    t = t.drop_duplicates(subset=col, keep='first').rename(columns={col: 'UNIT'})
    return t.reset_index(drop=True)


def picks_from_tops(tops):
    """{井: tops DataFrame} → {井: {單元: TVDSS}}"""
    return {n: dict(zip(t['UNIT'], t['TVDSS'])) for n, t in tops.items()}


def detect_markers(z, g, cfg, step=1.0):
    """回傳候選標誌層 DataFrame(TVDSS, type, strength)。"""
    n = max(2, int(cfg.marker_window_m / step))
    s = pd.Series(g)
    above = s.rolling(n).mean().shift(1)               # 界面以上 n 個樣本平均
    below = s[::-1].rolling(n).mean()[::-1]            # 界面以下 n 個樣本平均
    contrast = (below - above).values
    cands = []
    order = np.argsort(-np.nan_to_num(np.abs(contrast)))
    taken = np.zeros(len(g), bool)
    for i in order:
        if np.isnan(contrast[i]) or abs(contrast[i]) < cfg.marker_step_api:
            break
        if taken[max(0, i - n): i + n].any():
            continue
        taken[i] = True
        cands.append((z[i], 'step: GR up (downward)' if contrast[i] > 0 else 'step: GR down (downward)',
                      abs(contrast[i])))
    thr = np.nanpercentile(g, 99)
    for i in range(1, len(g) - 1):
        if g[i] > thr and g[i] == np.max(g[max(0, i - n): i + n + 1]):
            cands.append((z[i], 'peak: high GR', g[i] - np.nanmedian(g)))
    return pd.DataFrame(cands, columns=['TVDSS', 'type', 'strength']).sort_values('TVDSS').reset_index(drop=True)


def match_tops(picks, cands, tol):
    """每個頂界最近的候選標誌層距離；<= tol 視為「測井可辨識」。"""
    rows = []
    for u, zt in picks.items():
        if cands.empty:
            rows.append((u, zt, np.nan, None, 0.0, False)); continue
        i = int(np.argmin(np.abs(cands['TVDSS'] - zt)))
        dist = cands['TVDSS'].iloc[i] - zt
        rows.append((u, zt, dist, cands['type'].iloc[i], cands['strength'].iloc[i], abs(dist) <= tol))
    return pd.DataFrame(rows, columns=['UNIT', 'TVDSS', 'nearest_marker_dist', 'marker_type',
                                       'marker_strength', 'recognisable'])


def choose_datum(matches, units, cfg):
    """matches = {井: match_tops 結果}。回傳 (datum, 評分表)。"""
    rows = []
    for u in units:
        hit = [m.set_index('UNIT').loc[u] for m in matches.values() if u in set(m['UNIT'])]
        rec = [h['recognisable'] for h in hit]
        strength = [h['marker_strength'] for h in hit if h['recognisable']]
        rows.append({'UNIT': u, 'wells_with_unit': len(rec),
                     'recognisable_ratio': np.mean(rec) if rec else 0,
                     'mean_marker_strength': np.mean(strength) if strength else 0})
    score = pd.DataFrame(rows).set_index('UNIT')
    if cfg.datum and cfg.datum in score.index:          # 指定的標準層必須是這組井共有的單元
        return cfg.datum, score
    best = score.sort_values(['recognisable_ratio', 'wells_with_unit', 'mean_marker_strength'], ascending=False)
    return best.index[0], score


def plot_markers(name, z, g, cands, picks, cfg):
    fig, ax = plt.subplots(figsize=(6, 11))
    ax.plot(g, z, 'k', lw=0.6)
    for _, r in cands.iterrows():
        c = 'purple' if r['type'].startswith('peak') else 'red'
        ax.axhline(r['TVDSS'], color=c, lw=1.0, ls='--', alpha=0.8)
    for u, zt in picks.items():
        ax.axhline(zt, color=darken(unit_color(u)), lw=2.5, alpha=0.6)
        ax.text(1.0, zt, f' {u}', transform=ax.get_yaxis_transform(), fontsize=8, va='center')
    ax.set_xlim(0, 200); ax.invert_yaxis()
    ax.set_xlabel('GR_N (API)'); ax.set_ylabel('TVDSS (m)')
    ax.set_title(f'Step 6 Markers - {name}\nred dashed: GR step, purple dashed: GR peak, thick: NPD tops', fontsize=10)
    fig.tight_layout()
    return fig
