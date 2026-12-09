"""作品集：中英兩版靜態網頁。

    python build_portfolio.py           → portfolio/index_zh.html、portfolio/index_en.html

圖片在 portfolio/img/（論文圖轉 WebP、儀表板與簡報截圖）。
首圖用真實資料：跑 wellcorr 流程，取剖面 5 口井的正規化 GR 與 NPD 分層，以拉平標準層為 0
（快取在 portfolio/hero.json；刪掉就重算）。
另一語言版的網址寫在 portfolio/links.json（{"zh": "...", "en": "..."}），有就在頁首放切換連結；
"deck_zh"／"deck_en" 是簡報網址，"repo" 是原始碼網址（放在頁尾）。

網站（GitHub Pages）：
    python build_portfolio.py --site    → 另外輸出 docs/index.html（中文）、docs/en.html（英文）與 docs/img/，
                                          語言切換與簡報改用站內相對連結（簡報由 build_slides.py --site 產生）
"""
import dataclasses
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import Environment, FileSystemLoader
from PIL import Image

ROOT = Path(__file__).resolve().parent
P = ROOT / 'portfolio'
SITE = ROOT / 'docs'
SITE_PAGES = {'zh': 'index.html', 'en': 'en.html'}
SITE_LINKS = {**SITE_PAGES, 'deck_zh': 'slides-zh.html', 'deck_en': 'slides-en.html'}
TOP, BOT, STEP = -640, 90, 2          # 首圖深度範圍（相對拉平標準層，m）與取樣間距


# ---------------------------------------------------------------- 資料
def hero_data():
    cache = P / 'hero.json'
    if cache.exists():
        return json.loads(cache.read_text('utf-8'))
    sys.path.insert(0, str(ROOT))
    from wellcorr import pipeline, s01_load
    from wellcorr.config import Config
    cfg = Config(data_path=str(ROOT / 'train.csv'))
    df, _, _ = s01_load.load_data(dataclasses.replace(cfg, wells=None))
    R = pipeline.run(df, cfg, log=lambda s: None)
    tops = R.well_tops[R.well_tops['SOURCE'].str.startswith('reference')]
    xy = R.inv.loc[R.order, ['X', 'Y']].to_numpy()
    wells = []
    for i, name in enumerate(R.order):
        t = tops[tops['WELL'] == name].sort_values('TVDSS')
        d0 = float(t.loc[t['UNIT'] == R.datum, 'TVDSS'].iloc[0])
        w = R.wells[name][['TVDSS', 'GR_N']].dropna()
        rel = w['TVDSS'] - d0
        w = w[(rel >= TOP - 20) & (rel <= BOT + 20)]
        g = w.groupby(((w['TVDSS'] - d0) / STEP).round().astype(int))['GR_N'].median()
        wells.append(dict(name=name, type=bool(name == R.type_well),
                          z=[int(k * STEP) for k in g.index], gr=[round(float(v), 1) for v in g.values],
                          tops=[[u.replace(' GP.', ''), round(float(z - d0), 1)] for u, z in zip(t['UNIT'], t['TVDSS'])],
                          km=None if i == 0 else round(float(np.hypot(*(xy[i] - xy[i - 1]))) / 1000, 1)))
    data = dict(datum=R.datum.replace(' GP.', ''), top=TOP, bot=BOT, step=STEP, cut=float(cfg.gr_cut), wells=wells)
    cache.write_text(json.dumps(data, separators=(',', ':')), 'utf-8')
    return data


def images():
    return {p.stem: dict(src=f'img/{p.name}', w=Image.open(p).width, h=Image.open(p).height)
            for p in sorted((P / 'img').glob('*.webp'))}


# ---------------------------------------------------------------- 文字（中／英）
def strings(hero, ml):
    km = sum(w['km'] or 0 for w in hero['wells'])
    cm = np.array(ml['cm'])
    cls = ml['classes']
    shale_recall = cm[0, 0] / cm[0].sum()
    ss_as_shale = cm[cls.index('Sandstone/Shale'), 0] / cm[cls.index('Sandstone/Shale')].sum()
    acc, base, f1 = ml['acc'] * 100, ml['baseline'] * 100, ml['f1']
    n_test = len(ml['test_wells'])
    feat_zh = {'GROUP': '地層群', 'DEPTH_MD': '深度 MD'}
    feat_en = {'GROUP': 'Group', 'DEPTH_MD': 'Depth (MD)'}
    imp = sorted(ml['importance'].items(), key=lambda kv: -kv[1])
    top = imp[0][1]

    zh = dict(
        lang='zh-Hant-TW', title='井測對比作品集', brand='FORCE 2020 井測對比', other='English',
        search=('FORCE 2020 北海測井資料的井測對比專案作品集。頁首是用真實 GR 曲線畫的五口井對比剖面，滑過可讀各井在同一深度的 GR 與地層群。'
                '往下依序是六個步驟與十個 Python 模組、論文格式圖表、Dash 互動儀表板、互動簡報與 XGBoost 岩性預測。'
                '屬於地質資料科學的個人專案頁、案例研究。'),
        nav=[('workflow', '流程'), ('results', '圖表'), ('dashboard', '儀表板'), ('deck', '簡報'), ('ml', '岩性預測'),
             ('tools', '工具')],
        h1='98 口北海井，|一套可重複執行的井測對比流程',
        lead=('以 FORCE 2020 公開測井資料（train.csv）為材料，依石油地質師的工作順序，把選井、品質控制、標誌層、剖面、'
              'DTW 自動對比到誤差檢核寫成 10 個 Python 模組，再做成 Jupyter 教學、Dash 互動儀表板、互動簡報與論文格式圖表。'),
        kpis=[('98', '口北海井'), ('1,170,511', '筆測井資料'), ('5', '個井區（Ward 群聚）'),
              (f'{km:.0f} km', '對比剖面，5 口井'), ('17.9 m', 'DTW 頂界平均誤差'),
              (f'{acc:.1f}%', f'岩性預測準確率，{n_test} 口未見過的井')],
        panel_aria='五口剖面井的 GR 曲線對比圖，以 VIKING 群頂拉平',
        panel_cap=(f'Area 1 的 5 口剖面井，以 VIKING 群頂拉平（藍線）。曲線是正規化後的 GR（0–150 API），色帶是 NPD 地層群，'
                   f'虛線連接相鄰井的同一地層頂界；井上方是相鄰井的實際距離，合計 {km:.1f} km。滑過圖面可讀各井在同一深度的 GR 與地層群。'),
        lbl=dict(type='標準井', axis='相對 VIKING 群頂深度 (m)', sand='GR < 75 API（低 GR）',
                 datum='VIKING 群頂（拉平基準）', gp=' 群', head=['井', '地層群', 'GR']),
        d_h2='四項成果，|共用同一套程式與數字',
        d_p='資料只讀一次、流程只寫一次：Notebook、儀表板、簡報和論文圖都呼叫同一個 wellcorr 套件，所以改一個參數，四處的數字一起更新。',
        deliver=[('10', 'wellcorr 套件', '一個步驟一個模組（s01–s10），另有 pipeline 串起全部步驟，以及 ipywidgets 版儀表板。'),
                 ('5', 'Dash 儀表板分頁', '單井分析、3D 分析、3D 井位圖、井測對比（6 個子頁）、岩性預測。'),
                 ('18', '互動簡報頁', '單一 HTML 檔，圖表可縮放、滑過看數值，方向鍵翻頁、目錄與全螢幕。'),
                 ('10 + 1', '論文格式圖表', '英文圖說，PDF 與 300 dpi PNG，174 mm 雙欄寬，另附 Table 1。')],
        w_h2='依地質師的順序：|六個步驟、|十個模組',
        w_p='每一步都產生可以檢查的結果，下一步才拿來用。右欄是這份資料實際跑出來的數字。',
        steps=[
            dict(c='HORDALAND', title='選井與 QC', mods=['s01_load', 's02_qc', 's03_depth', 's04_condition'],
                 desc=('先依井位用 Ward 群聚把 98 口井分成 5 區，在區內挑 15 km 內、GR 至少 1,000 筆、共有 5 個以上地層群的井，'
                       '沿井位主軸排成剖面。接著標出井況不良段（CALI − BS &gt; 2 in 或 |DRHO| &gt; 0.15）、以中位數取代 GR 尖峰、'
                       '檢查井斜並改用 TVDSS 比深度，最後把各井 GR 的 P5／P95 對齊剖面平均。'),
                 big='5 口井', res=f'Area 1，剖面長 {km:.0f} km；井斜最大 3.7°；正規化後 P5 = 9.6、P95 = 73.7 API'),
            dict(c='ROGALAND', title='單井解釋與標誌層', mods=['s05_petrophysics', 's06_markers'],
                 desc=('由 GR 算泥質含量 Vsh（砂 &lt; 0.35、泥 &gt; 0.6），判讀電相與沉積韻律；自動找出 GR 階變與尖峰當標誌層候選，'
                       '再挑每口井都認得出、反應最強的頂界當拉平基準。'),
                 big='VIKING 群頂', res='5 口井都辨識得到，平均標誌強度 80 API'),
            dict(c='SHETLAND', title='對比剖面', mods=['s07_framework'],
                 desc=('構造剖面（TVDSS）看現今構造；以 VIKING 群頂拉平的地層剖面看沉積當時的厚度變化。'
                       '依地層群數、GR 覆蓋率、井況與位置替各井評分，選出標準井。'),
                 big='15/9-13', res='標準井評分 87.3，5 口井中最高'),
            dict(c='CROMER', title='DTW 細部對比', mods=['s08_autocorr'],
                 desc=('在框架標誌層 ROGALAND 與 VIKING 之間，用動態時間校正（DTW）讓兩條 GR 曲線局部伸縮後逐點配對，'
                       '從標準井往兩側一口接一口傳遞頂界（搜尋帶 30%）。'),
                 big='17.9 m', res='DTW 頂界相對 NPD 分層的平均絕對誤差（不含框架頂界與標準井）'),
            dict(c='VIKING', title='品質檢核', mods=['s09_validation'],
                 desc=('逐層算 DTW − NPD 誤差；相鄰井厚度變化超過 40% 或地層缺失就標記複查；'
                       '三口井繞一圈（A→B→C 對 A→C）檢查閉合。'),
                 big='10.2 m', res='閉合差平均（最大 31.0 m，n = 6）；15 個區間標記複查'),
            dict(c='VESTLAND', title='成果輸出', mods=['s10_export'],
                 desc='分層表、誤差表與厚度表輸出成 CSV，圖表存成圖檔，並回填到儀表板與簡報。',
                 big='54 筆分層', res='NPD 參考分層 34 筆、DTW 自動分層 20 筆'),
        ],
        r_h2='論文格式圖表：|10 張圖與 1 張表',
        r_p='全部用同一套色彩與字級、174 mm 雙欄寬，英文圖說寫在 captions.md。點圖可放大。',
        figs={'fig01': '圖 1　井位：依 5 個井區上色；(b) 為剖面的 5 口井。',
              'fig02': '圖 2　GR 正規化前後：各井 P5／P95 對齊剖面平均。',
              'fig03': '圖 3　標準井 15/9-13 的單井解釋：GR、Vsh、沉積韻律、岩性。',
              'fig04': '圖 4　構造剖面（TVDSS）。',
              'fig05': '圖 5　地層剖面，以 VIKING 群頂拉平。',
              'fig06': '圖 6　DTW：15/9-13 對 15/9-17 的成本矩陣與逐點配對。',
              'fig07': '圖 7　DTW 自動對比結果與 NPD 分層比較。',
              'fig08': '圖 8　換一口標準井，誤差怎麼變。',
              'fig09': '圖 9　各頂界誤差（DTW − NPD）。',
              'fig10': '圖 10　沿剖面的地層群厚度。'},
        find_big='17.9 → 10.9 m',
        find=('沒預期到的結果：評分規則選出的標準井 15/9-13 誤差 17.9 m，改用 16/7-5 當起點卻降到 10.9 m。'
              '16/7-5 位在剖面正中、井況最好（不良段 0.06%），只是少了兩個地層群；評分可能太看重地層群數，這是下一步要調整的地方。'),
        t_cap=('表 1　井分區統計（Ward 階層群聚，由南往北編號）。可對比＝GR 超過 1,000 筆且有 5 個以上地層群；'
               '範圍＝區內最遠兩井距離；井距＝最近鄰井距離的中位數；共有地層群＝區內 75% 以上的井都有。'),
        t_cols=['井區', '井數', '可對比', '剖面井', '範圍 (km)', '井距 (km)', '共有地層群'],
        b_h2='Dash 互動儀表板：|同一份資料，|五個角度',
        b_p=('建在 dashboard_3d.ipynb 裡，井測對比分頁拆成 8 個儲存格（1-13-1 到 1-13-8）。上方選井、選曲線，每個分頁同步更新；'
             '井測對比分頁可以自選剖面井、拉平標準層、標準井與 GR 截止值，按「執行對比」重跑整條流程。'),
        dash={'dash_corr_top': '井測對比分頁：上方是剖面設定與四個關鍵數字，下方 6 個子頁對應 6 個步驟（圖為 ① 選井與 QC）。',
              'dash_single': '單井分析：測井曲線與交會圖，依岩性或地層群上色。',
              'dash_3dmap': '3D 井位圖：98 口井的岩性柱。',
              'dash_corr_section_top': '③ 對比剖面：構造、拉平、DTW 三種模式切換。'},
        s_h2='互動簡報：|18 頁教學，|一個 HTML 檔',
        s_p=('由 build_slides.py 從同一套程式產生，簡報裡的數字和圖跟儀表板一致，改參數重跑就更新。'
             '方向鍵翻頁、O 開目錄、F 全螢幕，流程頁點任一步驟直接跳到那一頁。另有英文版。'),
        s_open='開啟互動簡報',
        slides={'deck_cover': '封面', 'deck_flow': '流程總覽：點步驟跳頁', 'deck_areas': '井分區：地圖與各區統計',
                'deck_interp': '單井解釋：Vsh、沉積韻律與標誌層', 'deck_dtw': 'DTW 自動對比結果',
                'deck_output': '成果：分層表與儀表板'},
        prev='上一張', next='下一張',
        m_h2='延伸：|用 XGBoost 預測岩性',
        m_p=(f'用 {len(ml["features"])} 個特徵（9 條測井曲線、深度與地層群）預測 {len(cls)} 類岩性。'
             f'{n_test} 口井完全不參與訓練，只拿來測試，量的是模型對沒看過的井的表現。'),
        m_acc='測試井準確率', m_base='全部猜 Shale（對照）',
        m_facts=[('加權 F1', f'{f1:.2f}'), ('訓練樣本', f'{ml["n_train"]:,}'), ('測試樣本', f'{ml["n_test"]:,}'),
                 ('訓練時間', f'{ml["train_secs"]:.0f} 秒')],
        m_imp='特徵重要性（gain）：地層群與 GR 最有用',
        imp=[(feat_zh.get(k, k), v, v / top) for k, v in imp],
        m_cap='儀表板的岩性預測分頁：實際與預測岩性、混淆矩陣。',
        m_find=(f'頁岩召回率 {shale_recall:.0%}，但砂頁岩互層有 {ss_as_shale:.0%} 被判成頁岩：混合岩性最難分，'
                '也是下一步加入視窗特徵（上下幾公尺的曲線變化）的理由。'),
        k_h2='工具與專案結構',
        tools=[('Python · pandas · NumPy', '資料載入、QC、深度轉換、統計'),
               ('SciPy', 'Ward 階層群聚（井分區）'),
               ('Plotly · Dash', '互動儀表板與簡報圖表'),
               ('ipywidgets · Jupyter', 'Notebook 版儀表板與逐步教學'),
               ('XGBoost · scikit-learn', '岩性預測與評估'),
               ('Jinja2', '從範本產生簡報與本頁'),
               ('Microsoft Edge（headless）', '匯出 PDF、300 dpi PNG 與截圖')],
        tree=[('wellcorr/', 's01_load … s10_export、pipeline、dashboard'),
              ('FORCE2020_correlation_workflow.ipynb', '逐步教學'),
              ('dashboard_3d.ipynb', 'Dash 儀表板'),
              ('XGBoost岩性預測_建模流程.ipynb', '岩性模型'),
              ('build_slides.py', '→ 互動簡報 HTML'),
              ('build_paper_figures.py', '→ paper_figures/'),
              ('build_portfolio.py', '→ 本頁'),
              ('train.csv', 'FORCE 2020 測井資料')],
        foot=('資料：FORCE 2020 機器學習競賽公開的挪威北海測井資料（train.csv）。NPD 地層分層當作參考答案，用來量測自動對比的誤差。'
              '本頁所有圖片都由專案程式產生。'),
        foot_link='資料集（GitHub）', repo_link='本專案原始碼（GitHub）', close='關閉',
    )

    en = dict(
        lang='en', title='Well Correlation Portfolio', brand='FORCE 2020 well correlation', other='中文',
        search=('Portfolio page for a well-log correlation project on the FORCE 2020 North Sea dataset. It opens with a five-well '
                'correlation panel drawn from real gamma-ray logs; hovering reads GR and group in every well at one depth. '
                'Below are the six-step workflow and its ten Python modules, paper-style figures, a Dash dashboard, '
                'interactive slides and an XGBoost lithology model. A geoscience data science case study.'),
        nav=[('workflow', 'Workflow'), ('results', 'Figures'), ('dashboard', 'Dashboard'), ('deck', 'Slides'),
             ('ml', 'Lithology'), ('tools', 'Tools')],
        h1='A repeatable well-log correlation workflow, built on 98 North Sea wells',
        lead=('Ten Python modules follow a petroleum geologist\'s steps on the public FORCE 2020 logs (train.csv), from well '
              'selection and QC to DTW auto-correlation and misfit checks. The same code drives a Jupyter tutorial, a Dash '
              'dashboard, interactive slides and paper-style figures.'),
        kpis=[('98', 'North Sea wells'), ('1,170,511', 'log samples'), ('5', 'well areas (Ward clustering)'),
              (f'{km:.0f} km', 'correlation section, 5 wells'), ('17.9 m', 'mean DTW misfit against NPD tops'),
              (f'{acc:.1f}%', f'lithology accuracy on {n_test} unseen wells')],
        panel_aria='Gamma-ray correlation panel of five section wells, flattened on the VIKING Group top',
        panel_cap=(f'The five section wells of Area 1, flattened on the top of the VIKING Group (blue line). Curves are normalized '
                   f'GR (0–150 API); colour bands are NPD lithostratigraphic groups, and dashed lines tie the same group top '
                   f'between neighbouring wells. Above the tracks are the true distances between wells, {km:.1f} km in total. '
                   f'Hover to read GR and group in every well at one depth.'),
        lbl=dict(type='type well', axis='Depth relative to VIKING Gp. top (m)', sand='GR < 75 API (low GR)',
                 datum='VIKING Gp. top (datum)', gp=' Gp.', head=['Well', 'Group', 'GR']),
        d_h2='Four deliverables, one code base',
        d_p=('The data is read once and the workflow written once: the notebooks, dashboard, slides and figures all call the '
             'same wellcorr package, so changing one parameter updates the numbers everywhere.'),
        deliver=[('10', 'wellcorr package', 'One module per step (s01–s10), a pipeline that chains them, and an ipywidgets dashboard.'),
                 ('5', 'Dash dashboard tabs', 'Single well, 3D analysis, 3D well map, well correlation (six sub-pages) and lithology prediction.'),
                 ('18', 'Interactive slides', 'One HTML file with zoomable charts, hover values, keyboard navigation, contents and full screen.'),
                 ('10 + 1', 'Paper-style figures', 'English captions, PDF and 300 dpi PNG at 174 mm two-column width, plus Table 1.')],
        w_h2='Six steps in the order a geologist works',
        w_p='Each step produces something you can check before the next one uses it. The right-hand column gives the actual numbers from this dataset.',
        steps=[
            dict(c='HORDALAND', title='Well selection and QC', mods=['s01_load', 's02_qc', 's03_depth', 's04_condition'],
                 desc=('Ward clustering of the well locations splits the 98 wells into 5 areas. Within an area, wells within 15 km '
                       'that have at least 1,000 GR samples and share 5 or more groups are ordered along the main axis of their '
                       'locations. Bad hole is flagged (CALI − BS &gt; 2 in or |DRHO| &gt; 0.15), GR spikes are replaced by the '
                       'median, deviation is checked so depths are compared in TVDSS, and each well\'s GR P5/P95 is matched to the section mean.'),
                 big='5 wells', res=f'Area 1, section {km:.0f} km long; max inclination 3.7°; normalized P5 = 9.6, P95 = 73.7 API'),
            dict(c='ROGALAND', title='Single-well interpretation and markers', mods=['s05_petrophysics', 's06_markers'],
                 desc=('Shale volume from GR (sand &lt; 0.35, shale &gt; 0.6), electrofacies and stacking motifs, then marker '
                       'candidates from GR steps and spikes. The top that every well shows, with the strongest response, becomes the datum.'),
                 big='VIKING Gp. top', res='Recognised in all 5 wells; mean marker strength 80 API'),
            dict(c='SHETLAND', title='Cross-sections', mods=['s07_framework'],
                 desc=('A structural section in TVDSS shows present-day structure; flattening on the VIKING top shows thickness '
                       'at the time of deposition. Wells are scored on groups present, GR coverage, hole condition and position to pick the type well.'),
                 big='15/9-13', res='Type-well score 87.3, the highest of the five'),
            dict(c='CROMER', title='DTW correlation', mods=['s08_autocorr'],
                 desc=('Between the framework tops ROGALAND and VIKING, dynamic time warping stretches and squeezes two GR curves '
                       'to match them sample by sample, passing tops outward from the type well one well at a time (search band 30%).'),
                 big='17.9 m', res='Mean absolute misfit of DTW tops against NPD tops (framework tops and type well excluded)'),
            dict(c='VIKING', title='Quality checks', mods=['s09_validation'],
                 desc=('Misfit DTW − NPD for every top; thickness changes above 40% or missing groups between neighbours are '
                       'flagged; loop ties (A→B→C against A→C) test consistency.'),
                 big='10.2 m', res='Mean loop-tie closure (max 31.0 m, n = 6); 15 intervals flagged for review'),
            dict(c='VESTLAND', title='Export', mods=['s10_export'],
                 desc='Tops, misfit and thickness tables are written to CSV and the figures to image files, feeding the dashboard and the slides.',
                 big='54 tops', res='34 NPD reference tops and 20 DTW picks'),
        ],
        r_h2='Paper-style figures: ten figures and a table',
        r_p='One colour scheme and type scale throughout, 174 mm two-column width, English captions in captions.md. Click a figure to enlarge it.',
        figs={'fig01': 'Fig. 1  Well locations coloured by area; (b) the five section wells.',
              'fig02': 'Fig. 2  GR before and after two-point normalization.',
              'fig03': 'Fig. 3  Type well 15/9-13: GR, shale volume, motifs and lithology.',
              'fig04': 'Fig. 4  Structural section in TVDSS.',
              'fig05': 'Fig. 5  Stratigraphic section flattened on the VIKING Gp. top.',
              'fig06': 'Fig. 6  DTW cost matrix and matched samples, 15/9-13 to 15/9-17.',
              'fig07': 'Fig. 7  DTW correlation compared with NPD tops.',
              'fig08': 'Fig. 8  Misfit by choice of type well.',
              'fig09': 'Fig. 9  Misfit per top (DTW − NPD).',
              'fig10': 'Fig. 10  Group thickness along the section.'},
        find_big='17.9 → 10.9 m',
        find=('An unexpected result: the scoring rule picks 15/9-13 as the type well (misfit 17.9 m), yet starting from 16/7-5 '
              'cuts the misfit to 10.9 m. 16/7-5 sits at the centre of the section with the least bad hole (0.06%) but has two '
              'fewer groups, so the score probably over-weights group count. That is the next thing to tune.'),
        t_cap=('Table 1  Well areas from Ward hierarchical clustering, numbered from south to north. Usable wells have more than '
               '1,000 GR samples and at least 5 groups; extent is the largest well-to-well distance; spacing is the median '
               'nearest-neighbour distance; common groups occur in at least 75% of the wells of an area.'),
        t_cols=['Area', 'Wells', 'Usable', 'Section', 'Extent (km)', 'Spacing (km)', 'Common groups'],
        b_h2='A Dash dashboard: one dataset, five views',
        b_p=('Built in dashboard_3d.ipynb, with the correlation tab split into eight cells (1-13-1 to 1-13-8). Pick a well and logs '
             'at the top and every tab updates; the correlation tab lets you choose section wells, datum, type well and GR cut-off, '
             'then reruns the whole workflow. Interface labels are in Traditional Chinese.'),
        dash={'dash_corr_top': 'Correlation tab: section settings and four key numbers on top, six sub-pages for the six steps below (shown: well selection and QC).',
              'dash_single': 'Single well: log tracks and a cross-plot coloured by lithology or group.',
              'dash_3dmap': '3D well map: lithology columns of all 98 wells.',
              'dash_corr_section_top': 'Cross-sections: structural, flattened and DTW modes.'},
        s_h2='Interactive slides: 18 teaching slides in one HTML file',
        s_p=('Generated by build_slides.py from the same code, so every number and chart matches the dashboard and updates on a '
             'rerun. Arrow keys turn pages, O opens the contents, F goes full screen, and the overview links to each step. '
             'The slides come in English and Traditional Chinese.'),
        s_open='Open the slides',
        slides={'deck_en_cover': 'Cover', 'deck_en_flow': 'Workflow overview with links to each step',
                'deck_en_areas': 'Well areas: map and statistics', 'deck_en_interp': 'Single-well interpretation',
                'deck_en_dtw': 'DTW correlation result', 'deck_en_output': 'Results: tops table and dashboard'},
        prev='Previous', next='Next',
        m_h2='Extension: predicting lithology with XGBoost',
        m_p=(f'{len(ml["features"])} features (nine logs, depth and group) predict {len(cls)} lithology classes. {n_test} wells are '
             'held out of training entirely, so the score measures performance on wells the model has never seen.'),
        m_acc='Accuracy on test wells', m_base='Always guess shale (baseline)',
        m_facts=[('Weighted F1', f'{f1:.2f}'), ('Training samples', f'{ml["n_train"]:,}'), ('Test samples', f'{ml["n_test"]:,}'),
                 ('Training time', f'{ml["train_secs"]:.0f} s')],
        m_imp='Feature importance (gain): group and GR matter most',
        imp=[(feat_en.get(k, k), v, v / top) for k, v in imp],
        m_cap='Dashboard lithology tab: actual against predicted lithology, confusion matrix.',
        m_find=(f'Shale is recalled {shale_recall:.0%} of the time, but {ss_as_shale:.0%} of interbedded sandstone/shale is called '
                'shale. Mixed lithologies are the hard part, which is why the next step adds window features (how the logs change '
                'over a few metres).'),
        k_h2='Tools and project layout',
        tools=[('Python · pandas · NumPy', 'loading, QC, depth conversion, statistics'),
               ('SciPy', 'Ward clustering of well locations'),
               ('Plotly · Dash', 'dashboard and slide charts'),
               ('ipywidgets · Jupyter', 'notebook dashboard and step-by-step tutorial'),
               ('XGBoost · scikit-learn', 'lithology model and evaluation'),
               ('Jinja2', 'slides and this page from templates'),
               ('Microsoft Edge (headless)', 'PDF, 300 dpi PNG and screenshot export')],
        tree=[('wellcorr/', 's01_load … s10_export, pipeline, dashboard'),
              ('FORCE2020_correlation_workflow.ipynb', 'step-by-step tutorial'),
              ('dashboard_3d.ipynb', 'Dash dashboard'),
              ('XGBoost岩性預測_建模流程.ipynb', 'lithology model'),
              ('build_slides.py', '→ interactive slides'),
              ('build_paper_figures.py', '→ paper_figures/'),
              ('build_portfolio.py', '→ this page'),
              ('train.csv', 'FORCE 2020 well logs')],
        foot=('Data: the public Norwegian North Sea well logs of the FORCE 2020 machine learning competition (train.csv). NPD '
              'group tops serve as the reference for measuring the misfit of automatic correlation. Every image on this page is '
              'produced by the project code.'),
        foot_link='Dataset on GitHub', repo_link='Project source code on GitHub', close='Close',
    )
    return {'zh': zh, 'en': en}


# ---------------------------------------------------------------- 組頁
def main(site=False):
    hero = hero_data()
    img = images()
    ml = json.loads((ROOT / 'lith_xgb_meta.json').read_text('utf-8'))
    tbl = pd.read_csv(ROOT / 'paper_figures' / 'Table01_well_areas.csv')
    rows = [dict(cells=[r['Area'], int(r['Wells']), int(r['Usable wells']), int(r['Section wells']),
                        f"{r['Extent (km)']:.1f}", f"{r['Spacing (km)']:.1f}", r['Common groups (≥ 75% of wells)']],
                 hl=bool(r['Section wells'])) for _, r in tbl.iterrows()]
    links_f = P / 'links.json'
    links = json.loads(links_f.read_text('utf-8')) if links_f.exists() else {}
    env = Environment(loader=FileSystemLoader(str(P)), autoescape=False, trim_blocks=True, lstrip_blocks=True)
    # 中文標題用「|」標出可以換行的地方，每段包成不拆開的 span（英文沒有「|」，照常換行）
    env.filters['ph'] = lambda s: ''.join(f'<span class="ph">{p}</span>' for p in s.split('|')) if '|' in s else s
    env.filters['plain'] = lambda s: s.replace('|', '')
    tpl = env.get_template('template.html')
    fonts = {'zh': ('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Noto+Sans+TC:wght@400;500;700'
                    '&family=Noto+Serif+TC:wght@600;700&family=Spectral:wght@500;600&display=swap'),
             'en': 'https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Spectral:wght@500;600&display=swap'}
    hero_json = json.dumps(hero, separators=(',', ':')).replace('</', '<\\/')
    # 一般版（portfolio/，連結讀 links.json）；--site 另出網站版（docs/，站內相對連結）
    targets = [(links, lambda lang: P / f'index_{lang}.html')]
    if site:
        (SITE / 'img').mkdir(parents=True, exist_ok=True)
        targets.append(({**links, **SITE_LINKS}, lambda lang: SITE / SITE_PAGES[lang]))
    for lang, t in strings(hero, ml).items():
        other = 'en' if lang == 'zh' else 'zh'
        for lk, path in targets:
            html = tpl.render(t=t, img=img, rows=rows, fonts=fonts[lang], hero_json=hero_json,
                              lbl_json=json.dumps(t['lbl'], ensure_ascii=False).replace('</', '<\\/'),
                              ml=ml, other_url=lk.get(other), other_lang=other,
                              deck_url=lk.get(f'deck_{lang}'), repo_url=lk.get('repo'))
            out = path(lang)
            out.write_text(html, 'utf-8')
            print(f'{out}  {out.stat().st_size // 1024} KB')
    used = sorted({k for k in img if k.startswith(('fig', 'dash_', 'deck_'))})
    print('images:', len(used))
    if site:
        for k in used:
            shutil.copy2(P / img[k]['src'], SITE / img[k]['src'])
        (SITE / '.nojekyll').touch()                     # 原樣發佈，不經 Jekyll 處理
        print(f'{SITE / "img"}  {len(used)} images')


if __name__ == '__main__':
    main(site='--site' in sys.argv[1:])
