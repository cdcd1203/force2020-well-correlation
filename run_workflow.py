"""一鍵執行完整井測對比流程（Step 0 ~ Step 10），圖表與表格輸出到 output/。

用法：
    py run_workflow.py                      # 找同資料夾的 train.csv，否則用合成資料
    py run_workflow.py 路徑\\train.csv        # 指定資料檔
"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from wellcorr import pipeline, s01_load, s10_export
from wellcorr.config import Config


def main(cfg=None):
    cfg = cfg or Config()
    df, demo, path = s01_load.load_data(cfg)
    print('資料來源：', path or '合成示範資料（找不到 train.csv / train.zip）')

    R = pipeline.run(df, cfg, log=lambda s: print('\n== ' + s))

    print('\n剖面井：', R.order)
    print('拉平標準層：', R.datum, '｜標準井：', R.type_well, '｜框架標誌層：', R.upper, '/', R.lower)
    print('\n誤差（自動 − 參考，m）：\n', R.mistie.round(1).to_string())
    print(f'\n厚度異常標記 {len(R.flags)} 筆')
    if not R.loops.empty:
        print('閉合誤差 |closure| 平均 = %.1f m' % R.loops['closure_m'].abs().mean())

    written = s10_export.export_all(cfg.out_dir, pipeline.tables(R), pipeline.figures(R))
    plt.close('all')
    print(f'\n輸出 {len(written)} 個檔案到 {cfg.out_dir}/')
    return R


if __name__ == '__main__':
    main(Config(data_path=sys.argv[1]) if len(sys.argv) > 1 else None)
