"""Step 0：專案參數。所有可調整的門檻集中在這裡，方便記錄與重現。"""
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Config:
    # --- 資料 ---
    data_path: Optional[str] = None      # 指定 train.csv / train.zip 的完整路徑（優先使用）
    data_candidates: tuple = ('train.csv', 'train.zip', 'data/train.csv', 'data/train.zip')
    unit_col: str = 'GROUP'              # 對比單元：'GROUP'（地層群）或 'FORMATION'（地層組）

    # --- 分區與選井 ---
    n_areas: int = 5                     # 依井位分幾區（Ward 群聚；區號由南往北）
    wells: Optional[List[str]] = None    # 手動指定剖面井序；None = 自動挑選
    n_wells: int = 5
    radius_m: float = 15000.0
    min_gr_samples: int = 1000
    min_common_units: int = 5            # 選出的井至少共有幾個地層單元

    # --- Step 2 品質控制 ---
    washout_in: float = 2.0              # CALI - BS 超過此值（英吋）視為井徑擴大
    drho_max: float = 0.15               # |DRHO| 超過此值（g/cc）密度不可信
    spike_window: int = 11               # 去尖峰的中位數視窗（樣本數）
    spike_api: float = 40.0              # 偏離中位數超過此值（API）視為尖峰

    # --- Step 3 深度 ---
    deviated_deg: float = 10.0           # 最大井斜超過此角度視為斜井

    # --- Step 4 條件化 ---
    step_m: float = 1.0                  # 重取樣間距
    smooth_m: float = 1.0                # 平滑視窗

    # --- Step 5 單井解釋 ---
    gr_cut: float = 75.0                 # 砂泥岩 GR 截止值（顯示用）
    vsh_sand: float = 0.35               # Vsh < 此值 → 砂岩
    vsh_shale: float = 0.60              # Vsh > 此值 → 泥岩
    motif_window_m: float = 20.0         # 沉積韻律判斷視窗
    motif_slope: float = 0.8             # GR 梯度門檻（API/m）

    # --- Step 6 標誌層 ---
    marker_window_m: float = 10.0        # 階變偵測的上下視窗
    marker_step_api: float = 25.0        # 上下平均差超過此值才算明顯界面
    marker_tol_m: float = 10.0           # 標誌層與分層頂界的容許距離
    datum: Optional[str] = None          # 拉平標準層；None = 自動挑選

    # --- Step 7/8 對比 ---
    type_well: Optional[str] = None      # 標準井；None = 自動挑選
    dtw_band_frac: float = 0.3           # DTW 搜尋帶寬（佔樣本數比例）；None = 不限制

    # --- Step 9 檢核 ---
    thick_change_flag: float = 0.40      # 相鄰井厚度變化超過 40% 標示複查

    # --- Step 10 輸出 ---
    out_dir: str = 'output'
