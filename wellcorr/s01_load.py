"""Step 1：資料載入、盤點與分區（Data Inventory）

地質師拿到資料的第一件事：清點有哪些井、每口井的深度範圍、有哪些曲線、
曲線完整度如何；再依井位把井分區，對比都在同一區裡做。
盤點與分區的結果決定後面哪些井、哪些曲線可以用。
"""
import os
import re

import numpy as np
import pandas as pd

CURVES = ['GR', 'RDEP', 'RMED', 'RHOB', 'NPHI', 'DTC', 'PEF', 'SP', 'CALI', 'BS', 'DRHO']
# 分區顏色（Okabe–Ito 色盲友善配色，依區號固定；不用紅色，紅色留給對比剖面）
AREA_COLORS = ['#0072B2', '#E69F00', '#009E73', '#CC79A7', '#56B4E9', '#F0E442', '#000000', '#999999']


def make_demo_data(seed=42):
    """產生 FORCE 格式的合成井資料（僅供練習流程，非真實地質）。

    內含：背斜構造、地層厚度橫向變化、層內不均勻增厚、各井 GR 刻度差異、
    井徑擴大（washout）與 GR 尖峰，讓 QC 與對比步驟都有東西可看。
    """
    rng = np.random.default_rng(seed)
    #        地層群,          厚度(m), GR平均, GR振幅, 岩性代碼, 厚度橫向趨勢
    groups = [('NORDLAND GP.',     500,  70, 10, 65000,  0.0),
              ('HORDALAND GP.',    750,  88, 12, 65000,  0.0),
              ('ROGALAND GP.',     260,  70, 22, 65030,  0.3),
              ('SHETLAND GP.',     380,  28,  8, 70032, -0.3),
              ('CROMER KNOLL GP.',  90,  60, 12, 80000,  0.4),
              ('VIKING GP.',       130, 105, 20, 65000,  0.5),
              ('VESTLAND GP.',     170,  50, 25, 30000, -0.4),
              ('DUNLIN GP.',       230,  85, 18, 65030,  0.2)]
    sig = {g[0]: (rng.normal(size=8), rng.uniform(0, 2*np.pi, 8)) for g in groups}
    nw, step, kb, seabed = 6, 0.1524, 25.0, 120.0
    xs = np.linspace(440000, 475000, nw)
    rows = []
    for k, x in enumerate(xs):
        t = k / (nw - 1)
        th = np.array([g[1] * (1 + g[5]*(t - 0.5) + rng.normal(0, 0.04)) for g in groups])
        tops = seabed + np.concatenate([[0], np.cumsum(th)[:-1]])
        uplift = 260 * np.sin(np.pi * t)
        tops[2:] -= uplift
        base = tops[-1] + th[-1]
        z = np.arange(450.0, base, step)
        gi = np.searchsorted(tops, z, side='right') - 1
        bnds = np.append(tops, base)
        rel = (z - bnds[gi]) / (bnds[gi+1] - bnds[gi])
        gr = np.empty_like(z); lith = np.empty(len(z), dtype=int)
        for i, g in enumerate(groups):
            m = gi == i
            if not m.any():
                continue
            a, ph = sig[g[0]]
            f = np.arange(1, 9)[:, None]
            rw = rel[m] + 0.12 * rng.normal() * np.sin(np.pi * rel[m])
            patt = (a[:, None] / f * np.sin(2*np.pi*f*rw + ph[:, None])).sum(0)
            patt = patt / (patt.std() + 1e-9)
            gr[m] = g[2] + g[3]*patt
            if g[0] == 'VIKING GP.':
                gr[m] += 55 * (rel[m] < 0.25)          # 熱頁岩標誌層
            lith[m] = g[4]
        gr += rng.normal(0, 6, len(z))
        gr = gr * rng.uniform(0.85, 1.15) + rng.uniform(-10, 10)   # 各井 GR 刻度差異
        sandy = np.isin(lith, [30000, 65030])
        lith[sandy & (gr < 60)] = 30000
        lith[sandy & (gr >= 60)] = 65000
        chalk = lith == 70032
        # 井徑擴大：集中在泥岩段
        wash = np.zeros(len(z), bool)
        cand = np.where(np.isin(gi, [1, 5]))[0]
        for _ in range(8):
            c = rng.choice(cand); L = int(rng.uniform(5, 20) / step)
            wash[c:c + L] = True
        bs = np.where(z < 1500, 12.25, 8.5)
        cali = bs + np.abs(rng.normal(0, 0.2, len(z))) + 3.0 * wash
        drho = rng.normal(0, 0.02, len(z)) + 0.2 * wash
        rdep = 0.6 * (1 + z/1500) * np.exp((100 - gr) / 55) * np.where(chalk, 3, 1)
        rhob = np.clip(1.95 + 0.00028*z + 0.12*chalk + rng.normal(0, 0.02, len(z)), 1.9, 2.8) - 0.25 * wash
        nphi = np.clip(0.48 - 0.00009*z + 0.0025*(gr - 70) - 0.08*chalk, 0.02, 0.6) + 0.1 * wash
        dtc = np.clip(165 - 0.03*z + 0.15*(gr - 70) - 25*chalk, 50, 175)
        sp_idx = rng.choice(len(z), 30, replace=False)
        gr[sp_idx] += rng.uniform(80, 150, 30)            # 儀器尖峰
        rows.append(pd.DataFrame({
            'WELL': f'DEMO-{k+1}', 'DEPTH_MD': z + kb,
            'X_LOC': x + rng.normal(0, 50), 'Y_LOC': 6480000 + 4000*np.sin(3*t),
            'Z_LOC': -z, 'GROUP': np.array([g[0] for g in groups])[gi], 'FORMATION': np.nan,
            'GR': gr, 'RDEP': rdep, 'RMED': rdep * 0.85, 'RHOB': rhob, 'NPHI': nphi, 'DTC': dtc,
            'CALI': cali, 'BS': bs, 'DRHO': drho,
            'FORCE_2020_LITHOFACIES_LITHOLOGY': lith}))
    return pd.concat(rows, ignore_index=True)


def load_data(cfg):
    """回傳 (df, is_demo, path)。找不到 FORCE 檔案時改用合成資料。"""
    if cfg.data_path and not os.path.exists(cfg.data_path):
        raise FileNotFoundError(f'找不到 cfg.data_path：{cfg.data_path}')
    cands = ([cfg.data_path] if cfg.data_path else []) + list(cfg.data_candidates)
    path = next((p for p in cands if os.path.exists(p)), None)
    if path:
        return pd.read_csv(path, sep=';'), False, path
    return make_demo_data(), True, None


def utm_to_lonlat(x, y, zone=31, north=True):
    """UTM 座標（m）→ 經緯度（度）。FORCE 2020 的 X_LOC / Y_LOC 是 UTM 31N。

    用 Snyder (1987) 的橫麥卡托反算公式（WGS84 橢球），區內誤差 < 1 m。
    原始資料若是 ED50 基準，和 WGS84 差約 100 m，畫地圖時看不出差別。
    """
    a, f, k0 = 6378137.0, 1 / 298.257223563, 0.9996
    e2 = f * (2 - f)
    ep2 = e2 / (1 - e2)
    e1 = (1 - np.sqrt(1 - e2)) / (1 + np.sqrt(1 - e2))
    x = np.asarray(x, dtype=float) - 500000.0
    y = np.asarray(y, dtype=float) - (0.0 if north else 10000000.0)
    mu = y / k0 / (a * (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256))
    phi = (mu + (3 * e1 / 2 - 27 * e1**3 / 32) * np.sin(2 * mu)
           + (21 * e1**2 / 16 - 55 * e1**4 / 32) * np.sin(4 * mu)
           + (151 * e1**3 / 96) * np.sin(6 * mu) + (1097 * e1**4 / 512) * np.sin(8 * mu))
    s, c, t = np.sin(phi), np.cos(phi), np.tan(phi)
    C, T = ep2 * c**2, t**2
    N = a / np.sqrt(1 - e2 * s**2)
    Rm = a * (1 - e2) / (1 - e2 * s**2) ** 1.5
    D = x / (N * k0)
    lat = phi - (N * t / Rm) * (D**2 / 2 - (5 + 3 * T + 10 * C - 4 * C**2 - 9 * ep2) * D**4 / 24
                                + (61 + 90 * T + 298 * C + 45 * T**2 - 252 * ep2 - 3 * C**2) * D**6 / 720)
    lon = (D - (1 + 2 * T + C) * D**3 / 6
           + (5 - 2 * C + 28 * T - 3 * C**2 + 8 * ep2 + 24 * T**2) * D**5 / 120) / c
    return np.degrees(lon) + (zone * 6 - 183), np.degrees(lat)


def inventory(df, unit_col='GROUP', utm_zone=31):
    """每口井一列：樣本數、MD 範圍、座標（UTM 與經緯度）、地層單元數、各曲線完整度。"""
    g = df.groupby('WELL')
    inv = pd.DataFrame({
        'n_samples': g.size(),
        'MD_top': g['DEPTH_MD'].min(), 'MD_base': g['DEPTH_MD'].max(),
        'X': g['X_LOC'].mean(), 'Y': g['Y_LOC'].mean(),
        'n_units': g[unit_col].nunique()})
    inv['LON'], inv['LAT'] = utm_to_lonlat(inv['X'], inv['Y'], utm_zone)
    curves = [c for c in CURVES if c in df]
    cov = g[curves].agg(lambda s: s.notna().mean()).add_prefix('cov_')
    return inv.join(cov)


# ---------------------------------------------------------------- 分區
def area_number(name):
    """'Area 3 (Q25)' → 3（排序用）。"""
    m = re.search(r'\d+', str(name))
    return int(m.group()) if m else 0


def _main_quadrants(wells, share=0.8):
    """一區裡井數最多的 NPD 象限（井名「/」前的數字），累計到 share 為止，例如 'Q15/16'。"""
    q = pd.Series([w.split('/')[0] for w in wells if '/' in w and w.split('/')[0].isdigit()], dtype=object)
    if q.empty:
        return ''
    vc = q.value_counts()
    keep = vc[vc.cumsum().shift(fill_value=0) < share * vc.sum()].index
    return 'Q' + '/'.join(sorted(keep, key=int))


def group_wells(inv, n_areas=5):
    """依井位把井分區：UTM 座標（km）做 Ward 階層式群聚，分成 n_areas 區。

    Ward 法每次合併「合併後區內變異增加最少」的兩群，分出來的區大小較平均、形狀較緊密。
    區號由南往北（Area 1 最南），名稱附上該區主要的 NPD 象限，例如 'Area 1 (Q15/16)'。
    回傳加上 AREA 欄的 inventory；沒有座標的井 AREA 為空。
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    inv = inv.copy()
    ok = inv.dropna(subset=['X', 'Y'])
    n = max(1, min(int(n_areas), len(ok)))
    if n == 1:
        lab = np.ones(len(ok), dtype=int)
    else:
        lab = fcluster(linkage(ok[['X', 'Y']].to_numpy(dtype=float) / 1000, 'ward'), n, 'maxclust')
    south_to_north = pd.Series(ok['Y'].to_numpy(), index=lab).groupby(level=0).mean().sort_values().index
    num = pd.Series(lab, index=ok.index).map({c: i + 1 for i, c in enumerate(south_to_north)})
    names = {}
    for a in sorted(num.unique()):
        quads = _main_quadrants(num.index[num == a])
        names[a] = f'Area {a} ({quads})' if quads else f'Area {a}'
    inv['AREA'] = num.map(names)
    return inv


def area_summary(inv, df, cfg, section=None, share=0.75):
    """各區統計（一區一列）：
        n_wells        井數
        n_usable       可對比井數：GR 樣本 > cfg.min_gr_samples、地層單元 >= cfg.min_common_units（和選井條件相同）
        n_section      對比剖面上的井數
        extent_km      區內最遠兩井的距離
        spacing_km     井距：每口井到最近鄰井距離的中位數
        MD_top_med、MD_base_med   測井頂、底深度的中位數
        n_common、common_units   共有地層：區內至少 share（75%）的井都有的地層單元，由淺到深
    """
    col = cfg.unit_col
    tops = df.dropna(subset=[col]).groupby(['WELL', col])['DEPTH_MD'].min()
    have = tops.index.to_frame(index=False)
    # 地層由淺到深的順序：每口井內的相對位置（0 = 最淺、1 = 最深）取平均；
    # 不用深度平均，因為各井深淺差很多（同一層在構造高處比低處淺幾百公尺）
    depth = tops.groupby(level='WELL').rank(pct=True).groupby(level=col).mean()
    usable = (inv['n_samples'] * inv['cov_GR'] > cfg.min_gr_samples) & (inv['n_units'] >= cfg.min_common_units)
    section = set(section or [])
    rows = {}
    for a, g in inv.dropna(subset=['AREA']).groupby('AREA'):
        xy = g[['X', 'Y']].to_numpy(dtype=float) / 1000
        d = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
        np.fill_diagonal(d, np.nan)
        cnt = have.loc[have['WELL'].isin(g.index), col].value_counts()
        common = sorted(cnt.index[cnt >= share * len(g)], key=lambda u: depth.get(u, np.inf))
        rows[a] = dict(n_wells=len(g), n_usable=int(usable.reindex(g.index).fillna(False).sum()),
                       n_section=sum(w in section for w in g.index),
                       extent_km=float(np.nanmax(d)) if len(g) > 1 else 0.0,
                       spacing_km=float(np.median(np.nanmin(d, axis=1))) if len(g) > 1 else np.nan,
                       MD_top_med=g['MD_top'].median(), MD_base_med=g['MD_base'].median(),
                       n_common=len(common), common_units=', '.join(str(u).replace(' GP.', '') for u in common))
    t = pd.DataFrame.from_dict(rows, orient='index')
    t = t.loc[sorted(t.index, key=area_number)]
    t.index.name = 'AREA'
    return t


def select_wells(inv, cfg, df):
    """挑選研究井：GR 完整、彼此相近，而且「共有的地層單元」夠多（才對比得起來）。

    以每口井為中心，由近到遠逐一加入鄰井；加入後共有單元數仍 >= min_common_units 才收。
    分數 = 井數、共有單元數高、平均距離短者優先。最後沿主要排列方向（PCA）排序。
    """
    if cfg.wells:
        return list(cfg.wells)
    ok = inv.dropna(subset=['X', 'Y'])
    ok = ok[(ok['n_samples'] * ok['cov_GR'] > cfg.min_gr_samples) & (ok['n_units'] >= cfg.min_common_units)]
    units = (df.dropna(subset=[cfg.unit_col]).groupby('WELL')[cfg.unit_col]
               .agg(lambda s: frozenset(s.unique())))
    names = list(ok.index)
    xy = ok[['X', 'Y']].values
    dist = np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])
    best, best_score = None, -np.inf
    for a in range(len(names)):
        chosen, common = [a], set(units[names[a]])
        for j in np.argsort(dist[a])[1:]:
            if dist[a, j] > cfg.radius_m or len(chosen) == cfg.n_wells:
                break
            c2 = common & units[names[j]]
            if len(c2) >= cfg.min_common_units:
                chosen.append(j); common = c2
        if len(chosen) < min(3, cfg.n_wells):
            continue
        score = len(chosen) * 100 + len(common) * 10 - dist[a, chosen].mean() / 1000
        if score > best_score:
            best, best_score = chosen, score
    if best is None:
        raise ValueError('找不到符合條件的井組：請加大 radius_m、降低 min_common_units，或用 cfg.wells 手動指定')
    sel = ok.iloc[best]
    c = sel[['X', 'Y']].values - sel[['X', 'Y']].values.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    return list(sel.index[np.argsort(c @ vt[0])])


def order_along_section(inv, names):
    """把任意井名清單沿主要排列方向（PCA 第一軸）排序。"""
    names = list(names)
    if len(names) < 3:
        return names
    sel = inv.loc[names].dropna(subset=['X', 'Y'])
    c = sel[['X', 'Y']].values - sel[['X', 'Y']].values.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    return list(sel.index[np.argsort(c @ vt[0])])


def plot_basemap(inv, wells):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 7))
    ok = inv.dropna(subset=['X', 'Y'])
    if 'AREA' in ok:                                   # 井依分區上色
        for i, a in enumerate(sorted(ok['AREA'].dropna().unique(), key=area_number)):
            g = ok[ok['AREA'] == a]
            ax.scatter(g['X'], g['Y'], s=12, c=AREA_COLORS[i % len(AREA_COLORS)], label=f'{a}, n = {len(g)}')
    else:
        ax.scatter(ok['X'], ok['Y'], s=12, c='lightgray', label='all wells')
    sel = inv.loc[wells]
    ax.plot(sel['X'], sel['Y'], 'r-o', label='correlation section')
    for n, r in sel.iterrows():
        ax.annotate(n, (r['X'], r['Y']), xytext=(4, 4), textcoords='offset points', fontsize=8)
    ax.set_aspect('equal'); ax.set_xlabel('X_LOC (m)'); ax.set_ylabel('Y_LOC (m)')
    ax.set_title('Step 1 Base map'); ax.legend()
    fig.tight_layout()
    return fig
