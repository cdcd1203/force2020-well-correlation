"""FORCE 2020 井測對比：論文用圖檔

    python build_paper_figures.py   →  paper_figures/
                                          Fig01_….pdf   向量檔（字型內嵌，投稿用）
                                          Fig01_….png   300 dpi 點陣檔（放 Word、簡報用）
                                          Table01_well_areas.csv   表 1：各區統計（依井位分區）
                                          captions.md   英文圖說與表說（數字都從計算結果來）

結構（一層做一件事）：
    1. 圖：沿用 dashboard_3d.ipynb 1-13 的畫圖函式（論文樣式 PAPER），和儀表板、互動簡報是同一套圖
    2. 版面：每張圖指定期刊欄寬（單欄 84 mm、1.5 欄 129 mm、雙欄 174 mm）與高度，並寫圖說
    3. 輸出：用電腦上的 Edge（或 Chrome）無頭模式把圖印成 PDF、截成 PNG，不需要另外安裝套件

改圖的樣式或內容 → dashboard_3d.ipynb 的 1-13；改尺寸或圖說 → 這支程式的 figure_list()。
地圖的海岸線由 plotly 從網路載入，輸出時需要連網。
"""
import os
import pathlib
import shutil
import subprocess
import tempfile

import numpy as np
import plotly
import plotly.graph_objects as go
from PIL import Image

from build_slides import HERE, compute, fig_typewell, load_dashboard

OUT_DIR = os.path.join(HERE, 'paper_figures')
DPI = 300
PX_PER_MM = 96 / 25.4                     # 瀏覽器的 1 px = 1/96 英吋
BROWSERS = [r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
            r'C:\Program Files\Microsoft\Edge\Application\msedge.exe',
            r'C:\Program Files\Google\Chrome\Application\chrome.exe',
            r'C:\Program Files (x86)\Google\Chrome\Application\chrome.exe']
SINGLE, ONE_HALF, DOUBLE = 84, 129, 174   # 期刊欄寬（mm）


# ================================================================ 1～2. 圖、尺寸與圖說
def figure_list(D, R, trial, cmap):
    """回傳 [(檔名, 圖, 寬 mm, 高 mm, 圖說), …]。"""
    cfg, err = R.cfg, D['corr_mean_err'](R)
    xy = R.inv.loc[R.order, ['X', 'Y']].to_numpy(dtype=float)
    km = np.sum(np.hypot(*np.diff(xy, axis=0).T)) / 1000
    ds = R.datum_score.loc[R.datum]
    a, b = next(iter(R.pairs))
    best = min(trial, key=trial.get)
    fl = R.flags
    n_jump = int(fl['note'].str.startswith('厚度突變').sum())
    n_missing = int(fl['note'].str.startswith('單元缺失').sum())
    lp = R.loops.dropna(subset=['closure_m'])
    safe = lambda n: n.replace('/', '-').replace(' ', '')

    figs = [
        ('Fig01_well_location', D['fig_corr_map'](R.inv, R.order), DOUBLE, 100,
         f"Location of the {len(R.inv)} FORCE 2020 wells in the Norwegian North Sea. (a) Regional setting; wells are "
         f"coloured by area ({len(R.areas)} areas from Ward clustering of the well locations, numbered from south to "
         f"north; Table 1), and the black box marks the extent of (b). "
         f"(b) The {len(R.order)} wells of the correlation section (red line), ordered along the "
         f"principal axis of the well cluster ({' → '.join(R.order)}; total length ≈ {km:.0f} km). "
         f"Coordinates converted from UTM zone 31N."),
        ('Fig02_GR_normalization', D['fig_corr_norm'](R), DOUBLE, 78,
         f"Gamma-ray (GR) distributions of the section wells within the {len(R.ref_units)} lithostratigraphic groups "
         f"common to all wells ({', '.join(R.ref_units)}). (a) After log quality control (GR_QC). (b) After two-point "
         f"normalization, which maps each well's 5th and 95th percentiles to the section means "
         f"(P5 = {R.norm.attrs['ref5']:.1f} API, P95 = {R.norm.attrs['ref95']:.1f} API; dashed lines). Bin width 4 API."),
        (f'Fig03_single_well_{safe(R.type_well)}', D['fig_corr_interp'](R, R.type_well, cmap), DOUBLE, 190,
         f"Single-well interpretation of type well {R.type_well}. From left: normalized GR with sand shading "
         f"(GR < {cfg.gr_cut:g} API) and automatically detected marker candidates (dashed; red = GR step, "
         f"purple = GR spike); shale volume (V_sh) with sand ({cfg.vsh_sand:g}) and shale ({cfg.vsh_shale:g}) cut-offs; "
         f"electrofacies motifs; FORCE 2020 lithology. Horizontal lines are NPD group tops. Depth in TVDSS."),
        ('Fig04_structural_section', D['fig_corr_section'](R, 'struct', cmap), DOUBLE, 175,
         f"Structural cross-section in TVDSS. Track backgrounds show lithostratigraphic groups; GR is scaled "
         f"0–150 API with yellow shading where GR < {cfg.gr_cut:g} API. Coloured lines are NPD group tops, solid within "
         f"wells and dashed between wells. Horizontal well spacing is schematic."),
        ('Fig05_stratigraphic_section', D['fig_corr_section'](R, 'strat', cmap), DOUBLE, 175,
         f"Stratigraphic cross-section flattened on the top of the {R.datum}, the datum recognised in every well "
         f"(recognisability {ds['recognisable_ratio']:.1f}; mean marker strength {ds['mean_marker_strength']:.0f} API). "
         f"Symbols as in Fig. 4."),
        (f'Fig06_DTW_{safe(a)}_{safe(b)}', D['fig_corr_dtw'](R, f'{a} → {b}', cmap), DOUBLE, 110,
         f"Dynamic time warping (DTW) between type well {a} and {b}. (a) Cost matrix of the normalized GR curves "
         f"(dark = similar) with the optimal warping path (red). (b) Matched samples (grey), tops in {a} and NPD tops "
         f"in {b} (solid), and DTW-predicted tops in {b} (red dashed). The warping is constrained between the framework "
         f"tops {R.upper} and {R.lower}, with a search band of {cfg.dtw_band_frac:.0%} of the samples."),
        ('Fig07_DTW_correlation', D['fig_corr_section'](R, 'dtw', cmap), DOUBLE, 130,
         f"Automatic correlation by DTW, propagated outward from type well {R.type_well} and flattened on the {R.datum}. "
         f"Coloured lines are DTW tops; black dotted lines are NPD tops. Mean absolute misfit {err:.1f} m "
         f"(framework tops and the type well excluded)."),
        ('Fig08_type_well_sensitivity', fig_typewell(D, R, trial), SINGLE, 72,
         f"Sensitivity of the DTW correlation to the choice of type well: mean absolute misfit against NPD tops when "
         f"each section well is used as the type well. Blue: well selected by the scoring rule "
         f"({R.type_well}, {trial[R.type_well]:.1f} m); the lowest misfit is obtained with {best} ({trial[best]:.1f} m)."),
        ('Fig09_misfit', D['fig_corr_mistie'](R), ONE_HALF, 72,
         f"Misfit of DTW tops relative to NPD tops (DTW − NPD, m; positive = DTW deeper). {R.upper} and {R.lower} are "
         f"framework tops and the type well is the reference, so their misfit is zero by construction. Loop ties "
         f"(A→B→C versus A→C) close to within {lp['closure_m'].abs().mean():.1f} m on average "
         f"(maximum {lp['closure_m'].abs().max():.1f} m; n = {len(lp)})."),
        ('Fig10_thickness', D['fig_corr_thick'](R, cmap), ONE_HALF, 80,
         f"Group thickness (top to next top) along the section. {len(fl)} intervals were flagged for review: "
         f"{n_jump} thickness changes greater than {cfg.thick_change_flag:.0%} between neighbouring wells and "
         f"{n_missing} groups missing in a well."),
    ]
    return figs


def area_table(R):
    """Table 1：各區統計（wellcorr area_summary），英文欄名；回傳 (表, 表說)。"""
    cfg = R.cfg
    t = R.areas.rename(columns={
        'n_wells': 'Wells', 'n_usable': 'Usable wells', 'n_section': 'Section wells', 'extent_km': 'Extent (km)',
        'spacing_km': 'Spacing (km)', 'MD_top_med': 'Log top MD (m)', 'MD_base_med': 'Log base MD (m)',
        'n_common': 'Common groups', 'common_units': 'Common groups (≥ 75% of wells)'})
    t = t.round({'Extent (km)': 1, 'Spacing (km)': 1, 'Log top MD (m)': 0, 'Log base MD (m)': 0})
    t.index.name = 'Area'
    sec = R.inv.at[R.order[0], 'AREA']
    caption = (f"Well areas from Ward hierarchical clustering of the well locations (UTM 31N), numbered from south "
               f"to north; the NPD quadrants (well-name prefix) holding most wells of each area are given in parentheses. "
               f"Usable wells have more than {cfg.min_gr_samples:,} GR samples and at least {cfg.min_common_units} "
               f"lithostratigraphic groups. Extent is the largest well-to-well distance; spacing is the median distance "
               f"to the nearest well; MD values are medians over the wells of the area. Common groups occur in at least "
               f"75% of the wells of an area (GP. omitted). The correlation section (Fig. 1b) lies in {sec}.")
    return t, caption


def tune(stem, fig):
    """少數圖印成小尺寸時要調整的地方（圖例位置、邊界）。"""
    if stem.startswith('Fig02'):
        fig.update_layout(margin_b=60, legend=dict(y=-0.24))
    if stem.startswith('Fig06'):
        fig.update_layout(margin_b=60, legend=dict(y=-0.13))
    return fig


# ================================================================ 3. 輸出
PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page { size: __W__px __H__px; margin: 0 }
html, body { margin: 0; padding: 0; background: white; }
#f { width: __W__px; height: __H__px; }
</style><script src="plotly.min.js"></script></head><body><div id="f"></div><script>
const fig = __FIG__;
Plotly.newPlot('f', fig.data, fig.layout, {staticPlot: true});
</script></body></html>"""


def find_browser():
    for p in BROWSERS:
        if os.path.exists(p):
            return p
    raise FileNotFoundError('找不到 Edge 或 Chrome：請把瀏覽器路徑加到 BROWSERS')


def render(fig, w_mm, h_mm, stem, work, browser):
    """一張圖 → PDF（向量）＋ PNG（DPI）。圖的像素尺寸＝實際印刷尺寸（96 px/in），字級就是印出來的大小。"""
    W, H = round(w_mm * PX_PER_MM), round(h_mm * PX_PER_MM)
    fig = go.Figure(fig).update_layout(width=W, height=H)
    page = PAGE.replace('__W__', str(W)).replace('__H__', str(H)).replace('__FIG__', fig.to_json().replace('</', '<\\/'))
    html = os.path.join(work, stem + '.html')
    with open(html, 'w', encoding='utf-8') as fh:
        fh.write(page)
    url = pathlib.Path(html).as_uri()
    base = [browser, '--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
            f'--user-data-dir={os.path.join(work, "profile")}',
            '--virtual-time-budget=20000', '--run-all-compositor-stages-before-draw']
    pdf, png = os.path.join(OUT_DIR, stem + '.pdf'), os.path.join(OUT_DIR, stem + '.png')
    for out in (pdf, png):
        if os.path.exists(out):
            os.remove(out)
    subprocess.run(base + ['--no-pdf-header-footer', f'--print-to-pdf={pdf}', url], capture_output=True, timeout=180)
    subprocess.run(base + ['--hide-scrollbars', f'--window-size={W},{H}', f'--force-device-scale-factor={DPI / 96}',
                           f'--screenshot={png}', url], capture_output=True, timeout=180)
    if not (os.path.exists(pdf) and os.path.exists(png)):
        raise RuntimeError(f'{stem}：瀏覽器沒有輸出檔案')
    with Image.open(png) as im:                     # 寫入 300 dpi，Word 插入時就是實際尺寸
        im.convert('RGB').save(png, dpi=(DPI, DPI))
    return pdf, png


def write_table(table):
    """Table 1 → CSV（貼進 Word／Excel 排版用）。"""
    t, _ = table
    path = os.path.join(OUT_DIR, 'Table01_well_areas.csv')
    t.to_csv(path, encoding='utf-8-sig')
    return path


def _markdown(t):
    cols = [t.index.name] + list(t.columns)
    fmt = lambda v: f'{v:g}' if isinstance(v, float) else str(v)
    rows = [[str(i)] + [fmt(v) for v in r] for i, r in zip(t.index, t.itertuples(index=False))]
    return '\n'.join(['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)] + ['| ' + ' | '.join(r) + ' |' for r in rows])


def write_captions(items, table):
    lines = ['# FORCE 2020 well correlation — figure captions', '']
    for i, (stem, _, w, h, cap) in enumerate(items, start=1):
        lines += [f'**Fig. {i}.** {cap}', '', f'*Files: `{stem}.pdf`, `{stem}.png` — {w} × {h} mm*', '']
    t, cap = table
    lines += ['---', '', f'**Table 1.** {cap}', '', _markdown(t), '', '*File: `Table01_well_areas.csv`*', '']
    path = os.path.join(OUT_DIR, 'captions.md')
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(lines))
    return path


def main():
    os.chdir(HERE)
    D = load_dashboard()
    df, R, trial = compute(D)
    cmap = D['color_maps'](df)
    items = figure_list(D, R, trial, cmap)
    os.makedirs(OUT_DIR, exist_ok=True)
    browser = find_browser()
    work = tempfile.mkdtemp(prefix='paper_figs_')
    try:
        with open(os.path.join(work, 'plotly.min.js'), 'w', encoding='utf-8') as fh:
            fh.write(plotly.offline.get_plotlyjs())
        for stem, fig, w, h, _ in items:
            render(tune(stem, fig), w, h, stem, work, browser)
            print(f'  {stem}  {w} × {h} mm')
    finally:
        shutil.rmtree(work, ignore_errors=True)
    table = area_table(R)
    write_table(table)
    write_captions(items, table)
    print(f'完成：{len(items)} 張圖（PDF＋{DPI} dpi PNG）、Table 1（CSV）與 captions.md → {OUT_DIR}')


if __name__ == '__main__':
    main()
