"""FORCE 2020 井測對比：互動網頁簡報（中、英兩版）

    python build_slides.py     →  FORCE2020_井測對比_互動簡報.html（中文）
                                  FORCE2020_Well_Correlation_Slides_EN.html（英文）
    兩份都是單一檔案；圖、數字共用同一次計算，只有文字不同。

結構（一層做一件事）：
    1. 載入儀表板定義：執行 dashboard_3d.ipynb 的 1-1～1-13 定義格，沿用同一套畫圖函式與配色
    2. 計算：train.csv → wellcorr 流程（Step 1～10），再做「標準井比較」實驗
    3. 圖：1-13 的 Plotly 圖（論文樣式、英文）放大字級給投影片用，另加「標準井比較」長條圖
    4. 表與數字：投影片上的表格、文字裡的數字都從計算結果來，不手打
    5. 組裝：slides/template.html（投影片內容）＋ deck.css（版面）＋ deck.js（翻頁與互動）＋ plotly.js

改投影片文字 → slides/template.html（中文）、slides/template_en.html（英文），兩份頁數與 id 要一致；
改圖 → dashboard_3d.ipynb 的 1-13（圖本來就是英文，兩版共用）；改完重跑這支程式。

地圖（井分區、選井）的海岸線要從網路讀。發佈成網頁（不能對外讀取）或離線時，改顯示預先畫好的圖：
    python build_slides.py  →  python slides/capture_maps.py（畫 slides/img/*.webp）→  python build_slides.py

網站（GitHub Pages）：
    python build_slides.py --site  →  另外輸出 docs/slides-zh.html、docs/slides-en.html，語言切換用站內相對連結
"""
import base64
import json
import os
import sys

import nbformat
import numpy as np
import plotly
import plotly.graph_objects as go
from jinja2 import Environment, FileSystemLoader

HERE = os.path.dirname(os.path.abspath(__file__))
NOTEBOOK = os.path.join(HERE, 'dashboard_3d.ipynb')
DATA = os.path.join(HERE, 'train.csv')
SLIDES_DIR = os.path.join(HERE, 'slides')
# 每個語言：範本、標題、輸出檔
LANGS = {
    'zh': dict(template='template.html', title='FORCE 2020 井測對比：互動簡報',
               out=os.path.join(HERE, 'FORCE2020_井測對比_互動簡報.html')),
    'en': dict(template='template_en.html', title='FORCE 2020 Well Correlation: Interactive Slides',
               out=os.path.join(HERE, 'FORCE2020_Well_Correlation_Slides_EN.html')),
}
OUT = LANGS['zh']['out']
SITE_DIR = os.path.join(HERE, 'docs')                  # GitHub Pages 網站
SITE_LINKS = {'zh': 'slides-zh.html', 'en': 'slides-en.html'}


# ================================================================ 1. 載入儀表板定義
def load_dashboard():
    """執行 dashboard_3d.ipynb 裡標題為「# 1-…」的定義格。
    這些格只定義函式與設定：不讀資料、不訓練模型、不啟動儀表板。"""
    sys.path.insert(0, HERE)                       # 讓 1-13 找得到 wellcorr/
    nb = nbformat.read(NOTEBOOK, as_version=4)
    D = {'__name__': 'dashboard_3d'}
    for cell in nb.cells:
        src = cell.source.lstrip()
        if cell.cell_type == 'code' and src.startswith('# 1-'):
            exec(compile(cell.source, f'dashboard_3d.ipynb｜{src.splitlines()[0]}', 'exec'), D)
    return D


# ================================================================ 2. 計算
def compute(D):
    """跑完整流程；再讓剖面上每口井輪流當標準井，比較 DTW 平均誤差。"""
    df = D['prepare'](D['load_data'](DATA))
    cfg = D['CORR_CFG']
    inv = D['corr_inventory'](df)                  # 井清單＋依井位分區（和儀表板同一個入口）
    wells = D['wc_load'].select_wells(inv, cfg, df)
    R = D['_CORR_CACHE'][D['corr_compute'](df, inv, wells)]
    trial = {}
    for tw in R.order:
        Rt = D['_CORR_CACHE'][D['corr_compute'](df, inv, wells, type_well=tw)]
        trial[tw] = D['corr_mean_err'](Rt)
    return df, R, trial


# ================================================================ 3. 圖
def for_slide(fig, base=19, k=1.45):
    """儀表板的圖 → 投影片用：拿掉固定高度（改由版面決定），字級放大。"""
    fig = go.Figure(fig)
    lay = fig.layout
    lay.height = None
    lay.width = None
    m = lay.margin
    fig.update_layout(font_size=base, hoverlabel_font_size=base - 1,
                      legend_font_size=round((lay.legend.font.size or 12) * k),
                      margin=dict(l=round((m.l or 60) * 1.35), r=round((m.r or 10) * 1.35) + 10,
                                  t=round((m.t or 30) * 1.35), b=round((m.b or 40) * 1.35)))
    for a in lay.annotations:
        a.font.size = round((a.font.size or 12) * k)
    for t in fig.data:                                    # 資料上的文字（熱圖數值、地名…）有寫死字級的也放大
        tf = getattr(t, 'textfont', None)
        if tf is not None and isinstance(tf.size, (int, float)):
            tf.size = round(tf.size * k)
    if lay.title.text:
        lay.title.font.size = round((lay.title.font.size or 14) * k)
    if lay.legend.orientation == 'h' and lay.legend.y is not None and lay.legend.y < 0:
        lay.legend.y, lay.legend.yanchor = -0.13, 'top'     # 圖下方的圖例：放在 x 軸標題下面，不重疊
    return fig


def _plain(arr):
    """numpy 陣列 → 一般 list（NaN → None），讓 deck.js 的 GR 截止滑桿可以直接讀。"""
    return [None if v is None or not np.isfinite(v) else round(float(v), 2) for v in np.asarray(arr, dtype=float)]


def fig_typewell(D, R, trial):
    """實驗：每口井輪流當標準井時的 DTW 平均誤差。藍色＝評分選定的標準井（論文樣式、英文）。"""
    order = list(R.order)
    vals = [trial[w] for w in order]
    best = order[int(np.nanargmin(vals))]
    blue = D['PAPER_COLORS'][0]
    # 說明文字和數值放在同一個標籤（上下兩行），字級怎麼放大都不會重疊
    labels = {R.type_well: f'<span style="color:{blue}">Selected by score</span>'}
    labels[best] = (f'<span style="color:{blue}">Selected by score,<br>lowest misfit</span>' if best == R.type_well
                    else 'Lowest misfit')
    fig = go.Figure(go.Bar(
        x=order, y=vals, width=0.55, cliponaxis=False, constraintext='none',
        marker=dict(color=[blue if w == R.type_well else '#bdbdbd' for w in order], line=dict(color='black', width=0.8)),
        text=[f'{labels[w]}<br>{v:.1f}' if w in labels else f'{v:.1f}' for w, v in zip(order, vals)],
        textposition='outside', textfont=dict(color='black'),
        hovertemplate='Type well %{x}<br>mean misfit %{y:.1f} m<extra></extra>'))
    fig.update_layout(template=D['PAPER'], showlegend=False, margin=dict(l=55, r=10, t=10, b=45),
                      xaxis=dict(title='Type well tested', type='category'),
                      yaxis=dict(title='Mean absolute misfit (m)', range=[0, max(vals) * 1.4]))
    return fig


def _bigger_marks(f, k=1.45):
    """地圖的點、線放大給投影片用（字由 for_slide 放大）。"""
    for t in f.data:
        if isinstance(t.marker.size, (int, float)):
            t.marker.size = round(t.marker.size * k)
        if t.line.width:
            t.line.width = t.line.width * k
    return f


def fig_map(D, R, k=1.45):
    """井位圖（經緯度地圖）：沿用儀表板的圖，井依分區上色。"""
    f = _bigger_marks(for_slide(D['fig_corr_map'](R.inv, R.order)), k)
    f.update_layout(legend=dict(y=-0.01, yanchor='top'), margin=dict(l=10, r=10, t=44, b=56))
    return f


def fig_areas(D, R, k=1.45):
    """井分區圖：單張區域地圖，井依分區上色、標區號，紅線＝對比剖面。
    投影片旁邊有分區表（區名前有同色圓點），圖例拿掉，地圖放大。"""
    f = _bigger_marks(for_slide(D['fig_corr_areas'](R.inv, R.order)), k)
    f.update_layout(showlegend=False, margin=dict(l=10, r=10, t=10, b=10), geo_domain_x=[0, 1])
    return f


def build_figures(D, R, trial, cmap):
    F = {'areas': fig_areas(D, R),
         'map': fig_map(D, R),
         'norm': for_slide(D['fig_corr_norm'](R))}
    for i, n in enumerate(R.order):                      # 單井解釋：前三條軌跡（截止線、砂岩塗色、GR）給滑桿用
        f = for_slide(D['fig_corr_interp'](R, n, cmap))
        f.update_layout(legend=dict(y=-0.01, yanchor='top'))   # 曲線刻度在上方，下方沒有軸標題：圖例貼近圖
        for t in f.data[:3]:
            t.x = _plain(t.x)
        F[f'interp{i}'] = f
    for mode in ('struct', 'strat', 'dtw'):
        F[f'sec-{mode}'] = for_slide(D['fig_corr_section'](R, mode, cmap))
    F['typewell'] = for_slide(fig_typewell(D, R, trial))
    for i, (a, b) in enumerate(R.pairs):
        f = for_slide(D['fig_corr_dtw'](R, f'{a} → {b}', cmap))
        f.data[0].z = np.asarray(f.data[0].z, dtype='float32')     # 成本矩陣用 float32，檔案小一半
        f.update_layout(legend_y=-0.22)                             # 圖比較矮：圖例再往下，避開 x 軸標題
        F[f'dtw{i}'] = f
    F['mistie'] = for_slide(D['fig_corr_mistie'](R))
    F['mistie'].update_layout(margin_l=240)                         # 地層名稱較長，留足左邊
    F['mistie'].update_traces(textfont_size=18)                     # 格子大：數值字級接近軸字
    F['thick'] = for_slide(D['fig_corr_thick'](R, cmap))
    return F


# ================================================================ 4. 表與數字
MOTIF_ZH = {'Bell': '鐘形：向上變細（河道）', 'Funnel': '漏斗形：向上變粗（三角洲前緣、濱面）',
            'Cylinder': '箱形：塊狀砂岩', 'Serrated': '鋸齒狀：無明顯趨勢', 'Shale': '頁岩：無韻律'}
MOTIF_EN = {'Bell': 'Bell: fining upward (channel)', 'Funnel': 'Funnel: coarsening upward (delta front, shoreface)',
            'Cylinder': 'Cylinder: blocky sandstone', 'Serrated': 'Serrated: no clear trend', 'Shale': 'Shale: no motif'}
# 計算結果裡要顯示在投影片上的詞（表格內容）
WORDS = {'zh': dict(yes='有', no='無', frame='框架', type_well='標準井', motifs=MOTIF_ZH),
         'en': dict(yes='yes', no='no', frame='framework', type_well='type well', motifs=MOTIF_EN)}


def _f(v, nd=1):
    return '—' if v is None or not np.isfinite(v) else f'{v:,.{nd}f}'


def build_content(D, df, R, trial, lang='zh'):
    W = WORDS[lang]
    cfg, inv = R.cfg, R.inv
    xy = inv.loc[R.order, ['X', 'Y']].to_numpy(dtype=float)
    S = dict(
        n_wells=df['WELL'].nunique(), n_rows=f'{len(df):,}', n_groups=df['GROUP'].nunique(),
        step=f"{df.groupby('WELL')['DEPTH_MD'].diff().median():.3f}",
        n_sec=len(R.order), order=list(R.order), sec_km=f'{np.sum(np.hypot(*np.diff(xy, axis=0).T)) / 1000:.0f}',
        radius_km=f'{cfg.radius_m / 1000:.0f}', min_gr=f'{cfg.min_gr_samples:,}', min_common=cfg.min_common_units,
        washout=f'{cfg.washout_in:g}', drho=f'{cfg.drho_max:g}', spike_api=f'{cfg.spike_api:g}',
        spike_win=cfg.spike_window,
        gr_cut=cfg.gr_cut, vsh_sand=cfg.vsh_sand, vsh_shale=cfg.vsh_shale, band=f'{cfg.dtw_band_frac:.0%}',
        marker_tol=f'{cfg.marker_tol_m:g}',
        datum=R.datum, type_well=R.type_well, upper=R.upper, lower=R.lower,
        ref_units=list(R.ref_units), mean_err=f'{D["corr_mean_err"](R):.1f}',
        ref5=f"{R.norm.attrs['ref5']:.1f}", ref95=f"{R.norm.attrs['ref95']:.1f}",
        max_incl=f"{R.dev['max_incl_deg'].max():.1f}", max_md_tvd=f"{R.dev['MD-TVD_m'].max():.1f}",
    )

    # ① 分區表：剖面所在的區標色；再找「井最多的區」對照（井多不一定好對比）
    A = R.areas                                         # 已依區號排序，顏色和地圖一樣依這個順序
    colors = D['AREA_COLORS']
    sec_area = inv.at[R.order[0], 'AREA']
    area_rows = [dict(area=f"Area {D['wc_area_number'](a)}", quads=a.partition('(')[2].rstrip(')') or '—',
                      color=colors[i % len(colors)], n=int(r['n_wells']), usable=int(r['n_usable']),
                      extent=_f(r['extent_km'], 0), spacing=_f(r['spacing_km']), common=int(r['n_common']),
                      sec=bool(r['n_section']))
                 for i, (a, r) in enumerate(A.iterrows())]
    big = A['n_wells'].idxmax()
    S.update(n_areas=len(A), sec_area=sec_area, sec_area_n=int(A.at[sec_area, 'n_wells']),
             sec_area_usable=int(A.at[sec_area, 'n_usable']), sec_area_n_common=int(A.at[sec_area, 'n_common']),
             big_area=big, big_n=int(A.at[big, 'n_wells']), big_extent=_f(A.at[big, 'extent_km'], 0),
             big_common=int(A.at[big, 'n_common']))

    # ① QC 表
    qc_rows =[dict(well=n, md=f"{inv.at[n, 'MD_top']:,.0f}–{inv.at[n, 'MD_base']:,.0f}",
                    badhole=_f(R.qc.at[n, 'badhole_%']), spike=_f(R.qc.at[n, 'GR_spike_%'], 2),
                    cali_bs=W['yes'] if R.qc.at[n, 'has_CALI_BS'] else W['no'],
                    incl=_f(R.dev.at[n, 'max_incl_deg']), gain=_f(R.norm.at[n, 'gain'], 2))
               for n in R.order]
    worst = R.qc['badhole_%'].idxmax()
    S.update(worst_well=worst, worst_bad=_f(R.qc.at[worst, 'badhole_%'], 0),
             no_bs=[n for n in R.order if not R.qc.at[n, 'has_CALI_BS']])
    gains = R.norm['gain']
    S.update(gain_lo=gains.idxmin(), gain_lo_v=_f(gains.min(), 2), gain_hi=gains.idxmax(), gain_hi_v=_f(gains.max(), 2))

    # ② 標準層評分
    ds = R.datum_score
    datum_rows = [dict(unit=u, wells=int(r['wells_with_unit']), ratio=_f(r['recognisable_ratio'], 1),
                       strength=_f(r['mean_marker_strength']), chosen=(u == R.datum)) for u, r in ds.iterrows()]
    S.update(datum_ratio=_f(ds.at[R.datum, 'recognisable_ratio'], 1),
             datum_strength=_f(ds.at[R.datum, 'mean_marker_strength'], 0),
             other_ratio_lo=_f(ds.drop(R.datum)['recognisable_ratio'].min(), 1),
             other_ratio_hi=_f(ds.drop(R.datum)['recognisable_ratio'].max(), 1))

    # ③ 標準井評分與實驗
    ts = R.type_score
    type_rows = [dict(well=w, units=int(r['n_units']), cov=_f(r['GR_coverage'], 1), bad=_f(r['badhole_%']),
                      cen=_f(r['centrality'], 1), score=_f(r['score']), err=_f(trial[w]), chosen=(w == R.type_well))
                 for w, r in ts.iterrows()]
    best = min(trial, key=trial.get)
    S.update(best_type=best, best_err=_f(trial[best]), auto_err=_f(trial[R.type_well]))

    # ⑤ 誤差、厚度、閉合
    mis = []
    for u in R.mistie.index:
        if u in (R.upper, R.lower):
            continue
        v = R.mistie.loc[u].drop(R.type_well, errors='ignore').dropna()
        if len(v):
            mis.append(dict(unit=u, lo=_f(v.min()), hi=_f(v.max()), worst=v.abs().idxmax(), worst_v=_f(v[v.abs().idxmax()])))
    fl = R.flags
    jumps = fl[fl['note'].str.startswith('厚度突變')]
    big = jumps.loc[jumps['change'].abs().idxmax()] if len(jumps) else None
    only_one = [(u, row.dropna().index[0], _f(row.dropna().iloc[0], 0))
                for u, row in R.thick.iterrows() if row.notna().sum() == 1]
    lp = R.loops.dropna(subset=['closure_m'])
    lmax = lp.loc[lp['closure_m'].abs().idxmax()] if len(lp) else None
    S.update(n_flags=len(fl), n_jump=len(jumps), n_missing=int(fl['note'].str.startswith('單元缺失').sum()),
             big=None if big is None else dict(unit=big['UNIT'], a=big['well_a'], b=big['well_b'],
                                                ta=_f(big['thick_a']), tb=_f(big['thick_b'])),
             only_one=only_one, loop_mean=_f(lp['closure_m'].abs().mean()), n_loops=len(lp),
             loop_max=None if lmax is None else dict(loop=lmax['loop'], unit=lmax['UNIT'], v=_f(lmax['closure_m'])))

    # ⑥ 分層表：每口井 NPD 參考 vs DTW（共有地層）
    tops = {}
    err_by_well = R.mistie.abs().mean()                 # 分層表預設顯示誤差最大的井，最有東西可看
    S['tops_default'] = err_by_well.idxmax() if err_by_well.notna().any() else R.type_well
    for n in R.order:
        rows = []
        for u in sorted(R.ref_units, key=lambda u: R.ref_picks[n].get(u, np.inf)):
            ref, dtw = R.ref_picks[n].get(u), R.auto_picks[n].get(u)
            kind = W['frame'] if u in (R.upper, R.lower) else (W['type_well'] if n == R.type_well else 'DTW')
            rows.append([u, _f(ref), _f(dtw), '—' if ref is None or dtw is None else f'{dtw - ref:+.1f}', kind])
        tops[n] = rows
    outputs = [f'{k}.csv' for k in D['wc_pipeline'].tables(R)] + [f'corr_section_{m}.html' for m in ('struct', 'strat', 'dtw')]

    motifs = [dict(color=c, label=next((v for k, v in W['motifs'].items() if name.startswith(k)), name))
              for name, c in D['WC_MOTIFS'].items()]
    return dict(S=S, area_rows=area_rows, qc_rows=qc_rows, datum_rows=datum_rows, type_rows=type_rows, mistie_rows=mis,
                tops=tops, outputs=outputs, motifs=motifs, pairs=[f'{a} → {b}' for a, b in R.pairs])


# ================================================================ 5. 組裝
def _script_json(obj_json):
    return obj_json.replace('</', '<\\/')          # 放進 <script> 裡也安全


MAP_FIGS = ('areas', 'map')          # 要從網路讀海岸線的地圖；slides/capture_maps.py 先畫成圖，讀不到時顯示


def static_images(lang):
    """slides/img/{lang}_{圖代號}.webp → data URI（沒有圖就不放，地圖讀不到海岸線時會是空白）。"""
    out = {}
    for k in MAP_FIGS:
        p = os.path.join(SLIDES_DIR, 'img', f'{lang}_{k}.webp')
        if os.path.exists(p):
            with open(p, 'rb') as fh:
                out[k] = 'data:image/webp;base64,' + base64.b64encode(fh.read()).decode('ascii')
    return out


def _links():
    """slides/links.json：發佈後的網址 {"zh": …, "en": …}；有就在導覽列放另一語言的連結。"""
    p = os.path.join(SLIDES_DIR, 'links.json')
    return json.load(open(p, encoding='utf-8')) if os.path.exists(p) else {}


def assemble(F, content, lang='zh', links=None, out=None):
    """links：各語言的網址（預設讀 slides/links.json）；out：輸出檔（預設 LANGS 裡的檔名）。"""
    L = LANGS[lang]
    links = _links() if links is None else links
    out = out or L['out']
    env = Environment(loader=FileSystemLoader(SLIDES_DIR), autoescape=True)
    read = lambda name: open(os.path.join(SLIDES_DIR, name), encoding='utf-8').read()
    html = env.get_template(L['template']).render(
        **content,
        title=L['title'],
        css=read('deck.css'), js=read('deck.js'),
        plotlyjs=plotly.offline.get_plotlyjs(),
        figs={k: _script_json(f.to_json()) for k, f in F.items()},
        static_imgs=static_images(lang),
        other_url=links.get('en' if lang == 'zh' else 'zh'),
        tops_json=_script_json(json.dumps(content['tops'], ensure_ascii=False)))
    with open(out, 'w', encoding='utf-8') as fh:
        fh.write(html)
    return out


def main(site=False):
    os.chdir(HERE)
    D = load_dashboard()
    df, R, trial = compute(D)
    cmap = D['color_maps'](df)
    F = build_figures(D, R, trial, cmap)
    for lang in LANGS:                                   # 圖與數字共用，只換文字
        content = build_content(D, df, R, trial, lang)
        outs = [assemble(F, content, lang)]
        if site:
            os.makedirs(SITE_DIR, exist_ok=True)
            outs.append(assemble(F, content, lang, links=SITE_LINKS,
                                 out=os.path.join(SITE_DIR, SITE_LINKS[lang])))
        for out in outs:
            print(f'完成：{out}（{os.path.getsize(out) / 1e6:.1f} MB）')


if __name__ == '__main__':
    main(site='--site' in sys.argv[1:])
