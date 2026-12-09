"""Jupyter 互動儀表板：左側控制面板、右側 Step 1~10 分頁。

用法（在 notebook 中）：
    from wellcorr.dashboard import CorrelationDashboard
    dash = CorrelationDashboard(data_path=r'...\\train.csv')
    dash.show()
"""
import dataclasses
import traceback

import ipywidgets as W
import matplotlib.pyplot as plt
from IPython.display import Markdown, display

from . import (pipeline, s01_load, s02_qc, s03_depth, s04_condition, s05_petrophysics,
               s06_markers, s07_framework, s08_autocorr, s09_validation, s10_export)
from .config import Config

AUTO = '（自動）'

TABS = [
    ('1 盤點選井', '先清點資料、挑選距離近且共有地層多的井，排成剖面。'),
    ('2 品質控制', '井徑擴大（紅色帶）段的密度、中子不可信；GR 尖峰以中位數取代，避免被誤認為標誌層。'),
    ('3 深度', '跨井對比必須用 TVDSS；偏離 1:1 線的是斜井，MD 會比垂深大。'),
    ('4 GR 正規化', '在所有井共有的地層區間做 P5/P95 正規化，消除儀器與年代造成的刻度差異。'),
    ('5 單井解釋', 'Vsh → 電相；GR 趨勢判斷沉積韻律：鐘形＝向上變細、漏斗形＝向上變粗、箱形＝塊狀砂岩。'),
    ('6 標誌層', '紅色虛線＝GR 階變，紫色虛線＝高 GR 尖峰。所有井都能辨識、響應最強的頂界當作拉平標準層。'),
    ('7 對比剖面', '構造剖面看現今構造；以標準層拉平的地層剖面看沉積時的厚度變化。'),
    ('8 DTW 細部對比', '每口井只給兩個框架標誌層，DTW 從標準井向兩側逐井傳遞其餘頂界。'),
    ('9 品質檢核', '誤差＝自動 − 參考；厚度突變或單元缺失可能是斷層、不整合、尖滅；閉合誤差反映傳遞累積的誤差。'),
    ('10 成果輸出', '分層表（MD、TVDSS、來源）與全部圖表輸出到 output 資料夾。'),
]


def _show_fig(fig):
    display(fig)
    plt.close(fig)


class CorrelationDashboard:
    def __init__(self, data_path=None, cfg=None):
        self.cfg = cfg or Config(data_path=data_path)
        self.df = self.inv = self.R = None
        self._busy = False
        self._build()

    # ------------------------------------------------------------------ 介面
    def _build(self):
        c = self.cfg
        st = {'description_width': '90px'}
        full = W.Layout(width='100%')
        self.w_path = W.Text(value=c.data_path or '', placeholder='train.csv 完整路徑；空白＝合成示範資料',
                             description='資料檔', style=st, layout=full)
        self.b_load = W.Button(description='載入資料', button_style='info', icon='folder-open', layout=full)
        self.w_unit = W.Dropdown(options=['GROUP', 'FORMATION'], value=c.unit_col, description='對比單元', style=st, layout=full)
        self.w_nwells = W.IntSlider(value=c.n_wells, min=3, max=10, description='井數', style=st, layout=full)
        self.w_radius = W.IntSlider(value=int(c.radius_m / 1000), min=5, max=60, description='半徑 (km)', style=st, layout=full)
        self.w_mincommon = W.IntSlider(value=c.min_common_units, min=3, max=10, description='最少共有單元', style=st, layout=full)
        self.b_auto = W.Button(description='自動選井', icon='magic', layout=full)
        self.w_wells = W.SelectMultiple(options=[], rows=8, description='剖面井', style=st, layout=full)
        self.w_gr_cut = W.IntSlider(value=int(c.gr_cut), min=30, max=120, description='GR 截止', style=st, layout=full)
        self.w_washout = W.FloatSlider(value=c.washout_in, min=0.5, max=5, step=0.25, description='井徑擴大 in', style=st, layout=full)
        self.w_spike = W.IntSlider(value=int(c.spike_api), min=10, max=100, step=5, description='尖峰 API', style=st, layout=full)
        self.w_datum = W.Dropdown(options=[AUTO], description='拉平標準層', style=st, layout=full)
        self.w_type = W.Dropdown(options=[AUTO], description='標準井', style=st, layout=full)
        self.b_run = W.Button(description='執行對比流程', button_style='success', icon='play', layout=full)
        self.b_export = W.Button(description='輸出成果到 output/', icon='download', layout=full)
        self.status = W.HTML('<i>請先載入資料</i>')

        panel = W.VBox([
            W.HTML('<b>① 資料</b>'), self.w_path, self.b_load,
            W.HTML('<b>② 選井</b>'), self.w_unit, self.w_nwells, self.w_radius, self.w_mincommon,
            self.b_auto, self.w_wells,
            W.HTML('<b>③ 參數</b>'), self.w_gr_cut, self.w_washout, self.w_spike, self.w_datum, self.w_type,
            W.HTML('<b>④ 執行</b>'), self.b_run, self.b_export, self.status,
        ], layout=W.Layout(width='330px', padding='6px', border='1px solid #ddd'))

        # 分頁內的選擇器
        self.sel_qc = W.Dropdown(description='井')
        self.sel_interp = W.Dropdown(description='井')
        self.sel_marker = W.Dropdown(description='井')
        self.sel_section = W.ToggleButtons(options=['構造剖面 (TVDSS)', '地層剖面 (拉平)', 'DTW 自動對比'])
        self.sel_pair = W.Dropdown(description='井對', layout=W.Layout(width='360px'))
        selectors = {1: self.sel_qc, 4: self.sel_interp, 5: self.sel_marker, 6: self.sel_section, 7: self.sel_pair}

        self.outs = [W.Output() for _ in TABS]
        pages = []
        for i, (title, note) in enumerate(TABS):
            head = [W.HTML(f'<div style="background:#f3f6fa;padding:6px 10px;border-left:4px solid #3c78d8">'
                           f'<b>Step {title}</b>：{note}</div>')]
            if i in selectors:
                head.append(selectors[i])
            pages.append(W.VBox(head + [self.outs[i]]))
        # 分頁列用會自動換行的按鈕，10 個步驟都看得到；W.Stack 一次只顯示一頁
        self.nav = W.ToggleButtons(options=[(t, i) for i, (t, _) in enumerate(TABS)], value=0,
                                   style={'button_width': '120px'})
        self.tabs = W.Stack(children=pages, selected_index=0)
        W.link((self.nav, 'value'), (self.tabs, 'selected_index'))

        self.ui = W.VBox([
            W.HTML('<h2 style="margin:4px 0">FORCE 2020 井測對比儀表板</h2>'
                   '<div style="color:#555">依石油地質標準流程：資料盤點 → QC → 深度 → 條件化 → 單井解釋 → '
                   '標誌層 → 對比框架 → 細部對比 → 品質檢核 → 輸出</div>'),
            W.HBox([panel, W.VBox([self.nav, self.tabs], layout=W.Layout(flex='1', overflow='auto',
                                                                         padding='0 0 0 8px'))]),
        ])

        self.b_load.on_click(lambda _: self._safe(self.load))
        self.b_auto.on_click(lambda _: self._safe(self.auto_select))
        self.b_run.on_click(lambda _: self._safe(self.run))
        self.b_export.on_click(lambda _: self._safe(self.export))
        for sel, fn in [(self.sel_qc, self.render_qc), (self.sel_interp, self.render_interp),
                        (self.sel_marker, self.render_markers), (self.sel_section, self.render_section),
                        (self.sel_pair, self.render_dtw)]:
            sel.observe(lambda _, fn=fn: None if self._busy else self._safe(fn), 'value')

    def show(self):
        display(self.ui)
        return self

    def start(self):
        """顯示儀表板，並自動載入資料、執行一次完整流程。"""
        self.show()
        self._safe(self.load)
        if self.df is not None:
            self._safe(self.run)
        return self

    # ------------------------------------------------------------------ 工具
    def _status(self, msg, color='#333'):
        self.status.value = f'<span style="color:{color}">{msg}</span>'

    def _safe(self, fn):
        try:
            fn()
        except Exception as e:
            self._status(f'⚠ {type(e).__name__}：{e}', 'crimson')
            with self.outs[self.tabs.selected_index or 0]:
                traceback.print_exc()

    def _current_cfg(self):
        return dataclasses.replace(
            self.cfg,
            data_path=self.w_path.value.strip() or None,
            unit_col=self.w_unit.value, n_wells=self.w_nwells.value,
            radius_m=self.w_radius.value * 1000.0, min_common_units=self.w_mincommon.value,
            gr_cut=float(self.w_gr_cut.value), washout_in=self.w_washout.value, spike_api=float(self.w_spike.value),
            datum=None if self.w_datum.value == AUTO else self.w_datum.value,
            type_well=None if self.w_type.value == AUTO else self.w_type.value,
            wells=s01_load.order_along_section(self.inv, self.w_wells.value) if self.w_wells.value else None)

    @staticmethod
    def _set_options(dd, options, keep=True):
        old = dd.value
        dd.options = options
        if keep and old in options:
            dd.value = old

    # ------------------------------------------------------------------ 動作
    def load(self):
        cfg = self._current_cfg()
        self._status('讀取資料中…（train.csv 約需 10–20 秒）')
        self.df, demo, path = s01_load.load_data(dataclasses.replace(cfg, wells=None))
        self.inv = s01_load.group_wells(s01_load.inventory(self.df, cfg.unit_col), cfg.n_areas)
        self.w_wells.options = list(self.inv.index)
        self._status(f'已載入 {path or "合成示範資料"}：{len(self.inv)} 口井')
        self.auto_select()

    def auto_select(self):
        if self.df is None:
            raise RuntimeError('請先載入資料')
        cfg = dataclasses.replace(self._current_cfg(), wells=None)
        self.inv = s01_load.group_wells(s01_load.inventory(self.df, cfg.unit_col), cfg.n_areas)
        order = s01_load.select_wells(self.inv, cfg, self.df)
        self.w_wells.value = tuple(order)
        self._set_options(self.w_type, [AUTO] + order)
        with self.outs[0]:
            self.outs[0].clear_output(wait=True)
            display(Markdown(f'**自動選井結果（沿剖面方向）：** {" → ".join(order)}'
                             f'｜所在分區：{self.inv.at[order[0], "AREA"]}'))
            _show_fig(s01_load.plot_basemap(self.inv, order))
            display(s01_load.area_summary(self.inv, self.df, cfg, section=order).round(1))
            display(self.inv.loc[order].round(2))
        self.tabs.selected_index = 0
        self._status(f'已選 {len(order)} 口井，可手動增減（Ctrl/Shift 多選），再按「執行對比流程」')

    def run(self):
        if self.df is None:
            raise RuntimeError('請先載入資料')
        cfg = self._current_cfg()
        if cfg.wells and len(cfg.wells) < 3:
            raise ValueError('至少選 3 口井')
        self.R = pipeline.run(self.df, cfg, self.inv, log=lambda s: self._status(f'計算中：{s}…'))
        R = self.R
        self._busy = True
        try:
            self._set_options(self.w_datum, [AUTO] + R.ref_units)
            self._set_options(self.w_type, [AUTO] + R.order)
            for dd in (self.sel_qc, self.sel_interp, self.sel_marker):
                self._set_options(dd, R.order)
            self._set_options(self.sel_pair, [f'{a} → {b}' for a, b in R.pairs])
        finally:
            self._busy = False
        self.render_all()
        self._status(f'完成 ✔ 標準層 <b>{R.datum}</b>｜標準井 <b>{R.type_well}</b>｜'
                     f'框架 {R.upper} / {R.lower}', 'green')

    def export(self):
        if self.R is None:
            raise RuntimeError('請先執行對比流程')
        figs = pipeline.figures(self.R)
        written = s10_export.export_all(self.R.cfg.out_dir, pipeline.tables(self.R), figs)
        plt.close('all')
        with self.outs[9]:
            display(Markdown(f'已輸出 **{len(written)}** 個檔案到 `{self.R.cfg.out_dir}/`'))
        self.tabs.selected_index = 9
        self._status(f'已輸出 {len(written)} 個檔案到 {self.R.cfg.out_dir}/', 'green')

    # ------------------------------------------------------------------ 各分頁
    def render_all(self):
        R, cfg = self.R, self.R.cfg
        with self.outs[0]:
            self.outs[0].clear_output(wait=True)
            display(Markdown(f'**剖面井序：** {" → ".join(R.order)}｜所在分區：{R.inv.at[R.order[0], "AREA"]}'))
            _show_fig(s01_load.plot_basemap(R.inv, R.order))
            display(R.areas.round(1))
            display(R.inv.loc[R.order].round(2))
        self.render_qc()
        with self.outs[2]:
            self.outs[2].clear_output(wait=True)
            display(R.dev.round(1))
            _show_fig(s03_depth.plot_md_tvd(R.wells))
        with self.outs[3]:
            self.outs[3].clear_output(wait=True)
            display(Markdown(f'**參考區間：** {", ".join(R.ref_units)}'))
            display(R.norm.round(2))
            _show_fig(s04_condition.plot_normalization(R.wells, cfg.unit_col, R.ref_units))
        self.render_interp()
        self.render_markers()
        self.render_section()
        self.render_dtw()
        self.render_validation()
        with self.outs[9]:
            self.outs[9].clear_output(wait=True)
            display(Markdown('按左側「輸出成果到 output/」寫出 CSV 與 PNG。分層表預覽：'))
            display(R.well_tops)

    def render_qc(self):
        if self.R is None or not self.sel_qc.value:
            return
        with self.outs[1]:
            self.outs[1].clear_output(wait=True)
            display(self.R.qc.round(2))
            _show_fig(s02_qc.plot_qc(self.R.wells[self.sel_qc.value], self.R.cfg))

    def render_interp(self):
        if self.R is None or not self.sel_interp.value:
            return
        n = self.sel_interp.value
        with self.outs[4]:
            self.outs[4].clear_output(wait=True)
            _show_fig(s05_petrophysics.plot_interpretation(self.R.wells[n], self.R.motifs[n], self.R.cfg,
                                                           self.R.cfg.unit_col))
            display(self.R.facies[self.R.facies['WELL'] == n].round(2))

    def render_markers(self):
        if self.R is None or not self.sel_marker.value:
            return
        n, R = self.sel_marker.value, self.R
        z, g = R.resampled[n]
        with self.outs[5]:
            self.outs[5].clear_output(wait=True)
            display(Markdown(f'**拉平標準層：{R.datum}**（評分如下）'))
            display(R.datum_score.round(2))
            box = W.Output()
            with box:
                _show_fig(s06_markers.plot_markers(n, z, g, R.cands[n], R.ref_picks[n], R.cfg))
            tbl = W.Output()
            with tbl:
                display(R.matches[n].round(1))
            display(W.HBox([box, tbl]))

    def render_section(self):
        if self.R is None:
            return
        R, cfg, mode = self.R, self.R.cfg, self.sel_section.value
        with self.outs[6]:
            self.outs[6].clear_output(wait=True)
            if mode.startswith('構造'):
                fig = s07_framework.plot_section(R.wells, R.ref_picks, unit_col=cfg.unit_col,
                                                 gr_cut=cfg.gr_cut, type_well=R.type_well)
            elif mode.startswith('地層'):
                fig = s07_framework.plot_section(R.wells, R.ref_picks, flatten_on=R.datum, unit_col=cfg.unit_col,
                                                 gr_cut=cfg.gr_cut, type_well=R.type_well)
            else:
                fig = s07_framework.plot_section(
                    R.wells, R.auto_picks, flatten_on=R.datum, unit_col=cfg.unit_col, gr_cut=cfg.gr_cut,
                    ref_picks=R.ref_picks, type_well=R.type_well,
                    title=f'DTW correlation propagated from {R.type_well} (dotted = NPD)')
            _show_fig(fig)
            display(Markdown('**標準井評分**'))
            display(R.type_score.round(2))

    def render_dtw(self):
        if self.R is None or not self.sel_pair.value:
            return
        a, b = self.sel_pair.value.split(' → ')
        with self.outs[7]:
            self.outs[7].clear_output(wait=True)
            _show_fig(s08_autocorr.plot_dtw_pair(self.R.pairs[(a, b)], a, b, self.R.ref_picks[b]))

    def render_validation(self):
        R = self.R
        with self.outs[8]:
            self.outs[8].clear_output(wait=True)
            _show_fig(s09_validation.plot_mistie(R.mistie))
            display(Markdown(f'**厚度異常標記：{len(R.flags)} 筆**'))
            display(R.flags.round(2) if not R.flags.empty else Markdown('無'))
            _show_fig(s09_validation.plot_thickness(R.thick))
            if not R.loops.empty:
                display(Markdown(f'**閉合檢查**：平均 |closure| = {R.loops["closure_m"].abs().mean():.1f} m'))
                display(R.loops.round(1))
