# FORCE 2020 井測對比（Well log correlation）

用 FORCE 2020 公開的北海測井資料，依石油地質師的工作順序做井測對比：選井、品質控制、標誌層、剖面、DTW 自動對比，到誤差檢核。流程寫成 10 個 Python 模組，同一套程式產出 Jupyter 教學、Dash 儀表板、中英兩版互動簡報與論文格式圖表。

*Well log correlation of 98 North Sea wells (FORCE 2020) following a petroleum geologist's workflow, with DTW automatic correlation, a Dash dashboard, bilingual interactive slides and paper-style figures.*

## 線上瀏覽

| | 中文 | English |
| --- | --- | --- |
| 作品集 | [開啟](https://cdcd1203.github.io/force2020-well-correlation/) | [Open](https://cdcd1203.github.io/force2020-well-correlation/en.html) |
| 互動簡報（18 頁） | [開啟](https://cdcd1203.github.io/force2020-well-correlation/slides-zh.html) | [Open](https://cdcd1203.github.io/force2020-well-correlation/slides-en.html) |

簡報檔約 12 MB，第一次開啟要等幾秒。方向鍵翻頁、O 開目錄、F 全螢幕。

## 成果

| 項目 | 數字 |
| --- | --- |
| 資料 | 98 口井、1,170,511 筆測井資料 |
| 井分區 | 依井位以 Ward 群聚分成 5 區 |
| 對比剖面 | 5 口井、約 34 km |
| DTW 自動對比 | 與 NPD 官方分層平均誤差 17.9 m；改用 16/7-5 當標準井為 10.9 m |
| 閉合檢查 | 平均 10.2 m，最大 31.0 m（6 組） |
| XGBoost 岩性預測 | 20 口未參與訓練的井準確率 73.9%（全猜頁岩 64.4%），加權 F1 0.71 |

## 專案結構

```
wellcorr/                      流程套件：一步一個模組
  s01_load … s10_export        選井與分區、QC、深度、GR 正規化、Vsh、標誌層、剖面、DTW、檢核、輸出
  pipeline.py                  串起全部步驟
  dashboard.py                 ipywidgets 版儀表板
run_workflow.py                一鍵跑完整流程，結果輸出到 output/
FORCE2020_correlation_workflow.ipynb   逐步教學
dashboard_3d.ipynb             Dash 互動儀表板（含井測對比分頁）
XGBoost岩性預測_建模流程.ipynb   岩性預測模型
build_slides.py                → 互動簡報（中文、英文各一個 HTML 檔）
slides/                        簡報範本、版面、播放程式、地圖備用圖
build_paper_figures.py         → paper_figures/（10 張圖與表 1，PDF 與 300 dpi PNG）
build_portfolio.py             → portfolio/（中英作品集網頁）
portfolio/                     作品集範本、連結設定、截圖與圖片
lith_xgb_meta.json             岩性模型的評估結果（作品集引用的準確率、混淆矩陣等）
docs/                          網站（GitHub Pages）：作品集、兩份簡報與圖片，用 --site 產生
```

## 執行

1. 從 [FORCE 2020 儲存庫](https://github.com/bolgebrygg/Force-2020-Machine-Learning-competition) 下載 `train.csv`，放在專案根目錄。這個檔案約 268 MB，超過 GitHub 單檔上限，所以不在這個儲存庫裡；資料授權請見原始儲存庫。
2. 安裝套件：

   ```
   pip install -r requirements.txt
   ```

3. 依需要執行：

   ```
   python run_workflow.py           # 完整流程；找不到 train.csv 時改用合成示範資料
   python build_slides.py           # 互動簡報
   python build_paper_figures.py    # 論文格式圖表
   python build_portfolio.py        # 作品集網頁（要用到上一行產生的表 1，請先執行它）
   ```

   要更新網站，加上 `--site`：`build_slides.py --site` 會另外輸出 `docs/slides-zh.html`、`docs/slides-en.html`，`build_portfolio.py --site` 會輸出 `docs/index.html`、`docs/en.html` 與 `docs/img/`，頁面之間用站內相對連結。推上 GitHub 後網站會自動更新。

   儀表板與教學請用 Jupyter 開啟對應的 `.ipynb`。

互動簡報的兩張地圖會從網路讀海岸線資料；離線或在不能對外讀取的網頁裡，會改顯示 `slides/img/` 的預先畫好的圖（用 `slides/capture_maps.py` 重畫，需要 Microsoft Edge）。

儲存庫只放原始碼、建置需要的素材和網站。下列檔案可以重新產生，所以不放：
- `output/`：執行 `run_workflow.py`
- `paper_figures/`：執行 `build_paper_figures.py`（圖也可以在網站上看）
- `portfolio/index_*.html`、`portfolio/hero.json`：執行 `build_portfolio.py`
- 根目錄的兩份簡報 HTML：執行 `build_slides.py`（內容與 `docs/` 裡的相同，只差語言切換連結）
- `lith_xgb.json`：執行岩性預測筆記本
- `iframe_figures/`：筆記本畫圖時產生
