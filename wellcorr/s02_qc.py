"""Step 2：測井資料品質控制（Log QC）

對比之前一定要先確認曲線可信：
- 井徑擴大（washout）：CALI 明顯大於鑽頭尺寸 BS → 密度、中子會讀到泥漿，數值失真
- 密度校正量 DRHO 過大 → 密度墊片貼壁不良
- GR 尖峰：儀器雜訊，會被誤認成標誌層
本步驟只「標記」與「修正」，原始曲線保留，修正後的曲線加上 _QC 後綴。
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def run_qc(w, cfg):
    w = w.copy()
    bad = pd.Series(False, index=w.index)
    if 'CALI' in w and 'BS' in w:
        bad |= (w['CALI'] - w['BS']) > cfg.washout_in
    if 'DRHO' in w:
        bad |= w['DRHO'].abs() > cfg.drho_max
    w['BADHOLE'] = bad

    med = w['GR'].rolling(cfg.spike_window, center=True, min_periods=1).median()
    w['GR_SPIKE'] = (w['GR'] - med).abs() > cfg.spike_api
    w['GR_QC'] = w['GR'].mask(w['GR_SPIKE'], med)          # 尖峰以中位數取代

    for c in ['RHOB', 'NPHI']:                              # 井況不良段的密度、中子設為空值
        if c in w:
            w[c + '_QC'] = w[c].mask(bad)
    return w


def qc_summary(wells):
    rows = {}
    for n, w in wells.items():
        rows[n] = {
            'GR_null_%': 100 * w['GR'].isna().mean(),
            'GR_spike_%': 100 * w['GR_SPIKE'].mean(),
            'badhole_%': 100 * w['BADHOLE'].mean(),
            'has_CALI_BS': ('CALI' in w and w['CALI'].notna().any()
                            and 'BS' in w and w['BS'].notna().any()),
            'has_DRHO': 'DRHO' in w and w['DRHO'].notna().any()}
    return pd.DataFrame(rows).T


def plot_qc(w, cfg, depth='DEPTH_MD', ylim=None):
    d = w[depth].values
    fig, axs = plt.subplots(1, 4, figsize=(13, 10), sharey=True)
    bad = w['BADHOLE'].values

    def shade(ax, lo, hi):
        ax.fill_betweenx(d, lo, hi, where=bad, color='red', alpha=0.25, lw=0)

    ax = axs[0]
    ax.plot(w['GR'], d, color='lightcoral', lw=0.6, label='GR raw')
    ax.plot(w['GR_QC'], d, color='green', lw=0.6, label='GR_QC (despiked)')
    sp = w['GR_SPIKE'].values
    ax.scatter(w['GR'].values[sp], d[sp], s=10, c='red', zorder=3, label='spike')
    ax.set_xlim(0, 250); ax.set_xlabel('GR (API)'); ax.legend(fontsize=7, loc='lower right')
    ax.set_ylabel(f'{depth} (m)')

    ax = axs[1]
    if 'CALI' in w:
        ax.plot(w['CALI'], d, 'k', lw=0.6, label='CALI')
    if 'BS' in w:
        ax.plot(w['BS'], d, 'b--', lw=0.8, label='BS')
    ax.set_xlim(6, 20); ax.set_xlabel('Caliper / Bit size (in)'); shade(ax, 6, 20)
    if ax.lines: ax.legend(fontsize=7, loc='lower right')

    ax = axs[2]
    if 'DRHO' in w:
        ax.plot(w['DRHO'], d, 'purple', lw=0.6)
        ax.axvline(cfg.drho_max, color='r', ls=':'); ax.axvline(-cfg.drho_max, color='r', ls=':')
    ax.set_xlim(-0.3, 0.4); ax.set_xlabel('DRHO (g/cc)'); shade(ax, -0.3, 0.4)

    ax = axs[3]
    if 'RHOB' in w:
        ax.plot(w['RHOB'], d, color='lightcoral', lw=0.6, label='RHOB raw')
        ax.plot(w['RHOB_QC'], d, 'r', lw=0.6, label='RHOB_QC')
    ax.set_xlim(1.7, 2.95); ax.set_xlabel('RHOB (g/cc)'); shade(ax, 1.7, 2.95)
    if ax.lines: ax.legend(fontsize=7, loc='lower right')

    for a in axs:
        a.grid(alpha=0.25)
    axs[0].set_ylim(ylim if ylim else (np.nanmax(d), np.nanmin(d)))
    fig.suptitle(f"Step 2 QC - {w['WELL'].iloc[0]}  (red band = bad hole)")
    fig.tight_layout()
    return fig
