"""把 Step 1 ~ Step 10 的計算串起來（只算、不畫圖）。

run_workflow.py 與 dashboard.py 共用這個流程，確保兩邊結果一致。
"""
from types import SimpleNamespace

import pandas as pd

from . import (s01_load, s02_qc, s03_depth, s04_condition, s05_petrophysics,
               s06_markers, s07_framework, s08_autocorr, s09_validation, s10_export)
from .common import order_units


def run(df, cfg, inv=None, log=print):
    col = cfg.unit_col
    R = SimpleNamespace(cfg=cfg)

    log('Step 1  資料盤點、分區與選井')
    R.inv = inv if inv is not None else s01_load.inventory(df, col)
    if 'AREA' not in R.inv:
        R.inv = s01_load.group_wells(R.inv, cfg.n_areas)
    R.order = s01_load.select_wells(R.inv, cfg, df)
    R.areas = s01_load.area_summary(R.inv, df, cfg, section=R.order)
    wells = {n: s03_depth.get_well(df, n) for n in R.order}

    log('Step 2  品質控制')
    wells = {n: s02_qc.run_qc(w, cfg) for n, w in wells.items()}
    R.qc = s02_qc.qc_summary(wells)

    log('Step 3  深度參考')
    R.dev = s03_depth.deviation_summary(wells, cfg)

    log('Step 4  GR 正規化')
    R.ref_units = s04_condition.common_units(wells, col)
    if not R.ref_units:
        raise ValueError('選出的井沒有共有的地層單元，請換井或改用 GROUP。')
    wells, R.norm = s04_condition.normalize_gr(wells, col, R.ref_units)

    log('Step 5  單井解釋')
    wells = {n: s05_petrophysics.add_vsh(w, R.norm.attrs['ref5'], R.norm.attrs['ref95'], cfg)
             for n, w in wells.items()}
    R.motifs = {n: s05_petrophysics.log_motifs(w, cfg) for n, w in wells.items()}
    R.facies = s05_petrophysics.facies_summary(wells, col)

    log('Step 6  標誌層與標準層')
    R.tops = {n: s06_markers.reference_tops(w, col) for n, w in wells.items()}
    R.ref_picks = s06_markers.picks_from_tops(R.tops)
    R.resampled, R.cands, R.matches = {}, {}, {}
    for n, w in wells.items():
        z, g = s04_condition.resample(w, 'GR_N', cfg.step_m, cfg.smooth_m)
        R.resampled[n] = (z, g)
        R.cands[n] = s06_markers.detect_markers(z, g, cfg)
        R.matches[n] = s06_markers.match_tops(R.ref_picks[n], R.cands[n], cfg.marker_tol_m)
    R.datum, R.datum_score = s06_markers.choose_datum(R.matches, R.ref_units, cfg)

    log('Step 7  對比框架')
    R.type_well, R.type_score = s07_framework.choose_type_well(wells, R.ref_picks, R.qc, cfg)

    log('Step 8  DTW 細部對比')
    R.upper, R.lower = s08_autocorr.choose_anchors(R.ref_units)
    anchors = {n: {R.upper: R.ref_picks[n][R.upper], R.lower: R.ref_picks[n][R.lower]} for n in R.order}
    R.auto_picks, R.pairs = s08_autocorr.propagate(wells, R.order, R.type_well, R.ref_picks[R.type_well],
                                                   anchors, R.upper, R.lower, cfg)

    log('Step 9  品質檢核')
    R.mistie = s09_validation.mistie_table(R.auto_picks, R.ref_picks)
    R.thick = s09_validation.thickness(R.ref_picks, order_units(R.ref_picks))
    R.flags = s09_validation.thickness_flags(R.thick, cfg)
    R.loops = s09_validation.loop_tie(wells, R.order, R.ref_picks, R.upper, R.lower, cfg)

    log('Step 10 成果表')
    R.well_tops = pd.concat([s10_export.tops_frame(R.ref_picks, wells, 'reference (NPD)'),
                             s10_export.tops_frame(R.auto_picks, wells, 'DTW auto')], ignore_index=True)
    R.wells = wells
    return R


def tables(R):
    return {'01_inventory': R.inv, '01_areas': R.areas, '02_qc_summary': R.qc, '03_deviation': R.dev,
            '04_gr_normalization': R.norm, '05_facies_by_unit': R.facies, '06_datum_score': R.datum_score,
            '07_type_well_score': R.type_score, '09_mistie': R.mistie, '09_thickness': R.thick,
            '09_thickness_flags': R.flags, '09_loop_tie': R.loops, '10_well_tops': R.well_tops}


def figures(R):
    """產生所有標準圖件（dict 名稱 → Figure）。"""
    cfg, col, first = R.cfg, R.cfg.unit_col, R.order[0]
    z, g = R.resampled[first]
    pair = next(iter(R.pairs))
    return {
        '01_basemap': s01_load.plot_basemap(R.inv, R.order),
        '02_qc': s02_qc.plot_qc(R.wells[first], cfg),
        '03_md_tvd': s03_depth.plot_md_tvd(R.wells),
        '04_normalization': s04_condition.plot_normalization(R.wells, col, R.ref_units),
        '05_interpretation': s05_petrophysics.plot_interpretation(R.wells[first], R.motifs[first], cfg, col),
        '06_markers': s06_markers.plot_markers(first, z, g, R.cands[first], R.ref_picks[first], cfg),
        '07a_structural_section': s07_framework.plot_section(R.wells, R.ref_picks, unit_col=col,
                                                             gr_cut=cfg.gr_cut, type_well=R.type_well),
        '07b_stratigraphic_section': s07_framework.plot_section(R.wells, R.ref_picks, flatten_on=R.datum,
                                                                unit_col=col, gr_cut=cfg.gr_cut, type_well=R.type_well),
        '08_dtw_pair': s08_autocorr.plot_dtw_pair(R.pairs[pair], *pair, R.ref_picks[pair[1]]),
        '08_auto_section': s07_framework.plot_section(
            R.wells, R.auto_picks, flatten_on=R.datum, unit_col=col, gr_cut=cfg.gr_cut, ref_picks=R.ref_picks,
            type_well=R.type_well, title=f'DTW correlation propagated from {R.type_well} (dotted = NPD)'),
        '09_mistie': s09_validation.plot_mistie(R.mistie),
        '09_thickness': s09_validation.plot_thickness(R.thick),
    }
