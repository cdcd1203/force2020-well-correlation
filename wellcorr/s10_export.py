"""Step 10：成果輸出（Deliverables）

對比成果要能交給下一個人用（建模、震測解釋、報告）：
- 分層表（well tops）：井名、單元、MD、TVDSS、來源（參考／自動對比）
- QC 表、厚度表、誤差表
- 圖件（PNG）
"""
import os
import numpy as np
import pandas as pd


def tops_frame(picks, wells, source):
    rows = []
    for n, p in picks.items():
        w = wells[n].dropna(subset=['TVDSS', 'DEPTH_MD']).sort_values('TVDSS')
        for u, z in p.items():
            md = float(np.interp(z, w['TVDSS'].values, w['DEPTH_MD'].values))
            rows.append({'WELL': n, 'UNIT': u, 'MD': round(md, 2), 'TVDSS': round(z, 2), 'SOURCE': source})
    return pd.DataFrame(rows).sort_values(['WELL', 'TVDSS']).reset_index(drop=True)


def export_all(out_dir, tables=None, figures=None, dpi=120):
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for name, t in (tables or {}).items():
        p = os.path.join(out_dir, f'{name}.csv')
        t.to_csv(p, encoding='utf-8-sig')            # utf-8-sig：Excel 開啟中文不會亂碼
        written.append(p)
    for name, fig in (figures or {}).items():
        p = os.path.join(out_dir, f'{name}.png')
        fig.savefig(p, dpi=dpi, bbox_inches='tight')
        written.append(p)
    return written
