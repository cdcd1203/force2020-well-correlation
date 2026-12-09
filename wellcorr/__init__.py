"""wellcorr：依石油地質井測對比標準流程分層的教學套件（FORCE 2020 資料）

步驟（模組）：
    config          Step 0  專案參數
    s01_load        Step 1  資料載入與盤點（Data inventory）
    s02_qc          Step 2  測井資料品質控制（Log QC）
    s03_depth       Step 3  深度參考統一（MD → TVDSS、井斜檢查）
    s04_condition   Step 4  曲線條件化（GR 正規化、平滑、重取樣）
    s05_petrophysics Step 5 單井解釋（Vsh、電相、沉積韻律）
    s06_markers     Step 6  標誌層辨識與標準層選定
    s07_framework   Step 7  對比框架（選井、標準井、構造／地層剖面）
    s08_autocorr    Step 8  細部對比（交互相關、DTW、由標準井向外傳遞）
    s09_validation  Step 9  對比品質檢核（誤差、厚度異常、閉合檢查）
    s10_export      Step 10 成果輸出
"""
