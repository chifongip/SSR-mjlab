# SSR-mjlab 5 地形 AMP 動作先驗資料集說明書

本文件記錄本專案（`SSR-mjlab`）針對 **AgiBot X2 Ultra（21 DoF, 50 Hz）** 所建置之 5 地形 Multi-Discriminator AMP 參考動作資料集 [assets/amp_dataset/](../assets/amp_dataset/)，對齊 [SSR_Paper.pdf](SSR_Paper.pdf) **Sec. 3.4（p. 6）**、**Table 8（p. 16）**、**Appendix A.8 Table 11（p. 17）** 與 **Appendix B.1（pp. 18–19）**。

---

## 1. 總覽與論文 Table 11 對照（PDF p. 17）

原論文（Appendix A.8, p. 17）結合私藏動捕與公開 AMASS 子集，共計 **`71` 段獨立片段 / `521 s`**，並跨地形重用平地與踏步片段。由於原論文未公開私藏動捕檔案，本專案全部採用本地驗證完畢之公開 **AMASS `SMPL-X N`（`KIT` `42` 段、`CMU` `24` 段、`ACCAD` `4` 段）+ `SMPLX_NEUTRAL.npz`**，共精選 **`70` 段獨立光學動捕（原始 `302.42 s`）**，並以精確 $C_2$ 矢狀面鏡像配對為 **`140` 檔（唯一鏡像總長 `604.84 s`，含跨地形重用磁碟約 `15 MB`）**。

### 1.1 5 地形分配矩陣與時長對照（嚴格對齊 Table 11 勾選結構）

| 地形目錄 (`assets/amp_dataset/`) | `Forward` | `Backward` | `Turn` | `Slope` | `Stairs` | `Step` | `Gap` | `Platform` | 論文 Table 11 總時長 | 本專案檔數（含鏡像） | 本專案總時長 | 5 幀視窗數 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`slope/`** | ✓ | ✓ | ✓ | ✓ | | | | | `261.3 s` | `68` 檔 | **`282.32 s`** | `13,844` |
| **`stairs/`** | ✓ | | ✓ | | ✓ | | | | `295.8 s` | `68` 檔 | **`309.64 s`** | `15,210` |
| **`discrete/`** | ✓ | | ✓ | | | ✓ | | | `136.0 s` | `46` 檔 | **`202.24 s`** | `9,928` |
| **`gap/`** | ✓ | | ✓ | | | | ✓ | | `174.5 s` | `46` 檔 | **`190.56 s`** | `9,344` |
| **`platform/`** | ✓ | | ✓ | | | ✓ | | ✓ | `181.6 s` | `60` 檔 | **`249.52 s`** | `12,236` |

### 1.2 8 類獨立動作子集統計

| 動作子集 | 獨立段數 | 原始時長 | $C_2$ 鏡像後時長 | 來源分布 | 涵蓋物理特徵與用途 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`Forward`** | `12` | `48.54 s` | `97.08 s` | `KIT 8` / `CMU 3` / `ACCAD 1` | 平地直行均勻分層覆蓋 `0.23–1.12 m/s`（慢走 4 段 `0.23–0.36`、中速 4 段 `0.40–0.71`、快走 4 段 `0.81–1.12 m/s`），已校正動捕棚 `< 2.5°` 地板微傾 |
| **`Turn`** | `5` | `22.66 s` | `45.32 s` | `KIT 4` / `ACCAD 1` | `45° / 90° / 180°` 步行轉彎與圓周步行（涵蓋 4 位受試者，移除多餘 `KIT/7` 重複取樣；與 `Forward` 合計維持 `17` 段平地基底），零側向蟹行跨步 |
| **`Backward`** | `6` | `24.60 s` | `49.20 s` | `KIT 4` / `ACCAD 2` | 平地後退步行 `-0.45 ~ -0.93 m/s`（依 Table 11 僅配置於 `slope/`） |
| **`Slope`** | `11` | `45.36 s` | `90.72 s` | `CMU/74 6` / `KIT 5` | 100% 實體斜坡動捕：上坡 `+4.8° ~ +13.7°`、下坡 `-4.7° ~ -5.1°`，零人工旋轉；已修剪 `CMU/74_{18,19}` 尾端過長靜止站立段 |
| **`Stairs`** | `17` | `83.62 s` | `167.24 s` | `CMU/83 3` / `KIT 14`（上 `7` / 下 `6` / 上下連續 `4`） | 階高 `15–21 cm`、100% 無扶手自然垂擺雙臂、均勻覆蓋 `0.18–0.41 m/s`（含去重後之 `CMU/83` 較快樓梯步態與 `KIT/513, 167, 423, 3, 359, 424` 流暢上下樓） |
| **`Step`** | `6` | `29.92 s` | `59.84 s` | `KIT 2` / `CMU/36 4` | 低踏石（`KIT 10–12 cm`）＋ 中高離散木塊（`CMU/36 15–25 cm`），覆蓋 `Discrete` 課程 `5–20 cm` 高度 |
| **`Gap`** | `6` | `24.08 s` | `48.16 s` | `KIT 5` / `CMU/08 1` | 單腳主導直立大跨步（`dx = 0.65–0.67 m`, `dz <= 0.17 m`, `flight = 0.00 s`），非跳躍、非跨欄 |
| **`Platform`** | `7` | `23.64 s` | `47.28 s` | `CMU/15,40,41` 精切 | 純單腳 `31–33 cm` 高抬膝直上＋屈膝緩衝直下（`flight = 0.00 s`），零跳箱、零寬甩臂 |
| **獨立合計** | **`70`** | **`302.42 s`** | **`604.84 s`** | **`KIT 42` / `CMU 24` / `ACCAD 4`** | 完整單段來源、裁切時間窗與追蹤指標詳見 [manifest.json](../assets/amp_dataset/manifest.json) |

---

## 2. 63 維格式規格與原生 MuJoCo 重定向流程

### 2.1 63 維 AMP 單幀格式（50 Hz）

每個 `.npz` 儲存鍵值 `frames`（`shape = (T, 63)`, `dtype = float32`, `dt = 0.02 s`）以及來源中繼資料（`source_file`, `start_s`, `end_s`, `slope_deg`），向量順序與 [observations.py](../src/ssr_mjlab/tasks/observations.py#L144-L157) `compute_amp_frame` 嚴格逐維對齊（右先左後、底座座標系、原始未縮放物理量；判別器取 5 幀歷史共 `315` 維）：

`[g_b(3), v_b(3), omega_b(3), q(21), dq(21), p_rh(3), p_lh(3), p_rf(3), p_lf(3)]`

### 2.2 全身 IK 重定向管線（[retarget_amass_to_x2.py](../scripts/retarget_amass_to_x2.py)）

- **零人工改寫擺動軌跡**：以純 PyTorch/NumPy `FastSmplxFK` 計算 22 關節世界位置與旋轉，重採樣至 50 Hz（線性位置插值 + $SO(3)$ `Slerp`），再於原生 MuJoCo（`build_x2_ultra_spec()`）以解析 Jacobian（`mj_jacBody` / `mj_jacSite`）執行阻尼最小二乘（LM）全身 IK。
- **解剖與幾何精確對齊**：
  1. **雙髖中點對應骨盆與自然微屈膝校準**：校正 SMPL-X `pelvis` 高於雙髖約 `10 cm` 的偏差及 `SMPLX_NEUTRAL.npz` 模板左右腿長不對稱（`L=0.7373 m` vs `R=0.7247 m`，統一以 `max(L, R)` 計算 `s_leg = L_leg_x2 / L_leg_human_max`）；並僅針對骨盆高出最低支撐踝之垂直分量施加 `pelvis_z_scale = 0.965`（保持足底貼地高度不變），搭配膝角下限 `>= 0.15 rad (8.6°)`，徹底消除慢走直腿鎖死，使平地步態維持自然中位底座高 `0.59–0.64 m`（對齊 `h_b^tar = 0.64 m`）與自然屈膝角度。
  2. **二連桿平面投影強膝部導引與 `0.98` 軟限位對齊**：保留真實人類 `hip–knee–ankle` 擺動平面並以 X2 實測大腿／小腿長（`0.320 m / 0.282 m`）搭配屈膝一致之 `max_reach` 解析投影膝關節目標；全部 21 關節 IK 上下限嚴格對齊訓練期 `JOINT_SOFT_LIMIT_FACTOR = 0.98` 內縮邊界（其中 `shoulder_roll` 內收安全上限 `±0.015 rad < ±0.0299 rad`），達成全資料集 **`0.0` 軟限位違規率**。
  3. **髖寬側向適配 + 輕量支撐足 XY 錨定**：自動補償 X2 較寬髖距（`0.274 m`）並保護足橫距下限（`min_foot_dy = 0.255 m`，確保最終 `min_feet_dy_m >= 0.218 m`）；僅於支撐期做小幅 XY 錨定（上限 `3.5 cm`）消除足底滑移，完全保留原始擺動弧線。
  4. **平地動捕棚地板剛體調平（`< 2.5°`）**：對平地類片段（`Forward / Backward / Turn / Gap`）沿行進主軸擬合地板微傾（例如 `CMU/07,08` 實驗室約 `1.0°–1.2°` 標定誤差），施加單一剛體旋轉使地面精確水平（`dr_z = 0.00 m`），不影響實體斜坡段。
  5. **單段剛體腳踝校準**：移除 AMASS MoSh 固定約 `-8°~-12°` 鞋底標記偏角，同時 100% 保留真實腳跟著地、腳尖離地與實體斜坡貼合角（實測全 11 檔斜坡支撐足與坡面誤差 `< 0.5°`）。
  6. **雙臂肢段向量重定向與 $C_2$ 鏡像**：以 X2 實際肩關節為基準沿人類上臂／前臂單位向量追蹤，搭配 `waist_yaw` 追蹤肩髖反相轉動；平滑後重新跑 `mj_kinematics` 與精確 $SO(3)$ log-map 微分匯出 63 維向量，再由 `mirror_amp_frame` ([symmetry.py](../src/ssr_mjlab/models/symmetry.py#L189-L204)) 生成精確鏡像配對。

---

## 3. 嚴格品質篩選準則與論文對照差異

1. **嚴格遵守動作物理語義（對應論文 Fig. 1, Table 1, Table 6）**：
   - `Gap` 為單腳主導直立大跨步、`Platform` 為單腳高抬膝邁上／緩衝邁下，全集 **0 雙腳跳躍（`flight = 0.00 s`）**、**0 側向蟹行**、**0 高速衝刺**。
   - 主動剔除視覺與幾何排雷出的瑕疵候選：`CMU/141_09`（高抬腿跨高欄 `dz = 0.50 m`）、`CMU/141_08`（寬擺臂離群片 `w_lat = 0.34 m, tilt = 26°`）、`KIT/183 & 423` 部分隱形扶欄杆上樓檔、`KIT/513/upstairs{05,06}`（過度前傾駝背 `15.2°–20.4°`）、`CMU/122`（與 `CMU/83` 完全重複）、`CMU/84/84_19`（實為斜坡而非樓梯）、`CMU/132/132_48`（潛行姿勢）以及 `KIT/12/WalkingStraightBackwards10`（動捕毛刺）。
2. **為何離線包含 $C_2$ 鏡像檔**：
   - [ppo_ssr.py](../src/ssr_mjlab/learning/ppo_ssr.py#L390-L508) 的 AMP 更新段與 [MotionClipDataset](../src/ssr_mjlab/models/amp.py#L255-L395) 採用非等變 MLP 判別器且不做線上鏡像；預存精確鏡像對可保證 5 地形皆嚴格滿足 `mean_vy = 0.0`、`mean_wz = 0.0`，避免真實人類慣用腳偏置與 SSR 的 $C_2$ 對稱策略訓練衝突。
   - 訓練時預設啟用 DDP 同步 `AmpObsNormalizer`（每輪以新 rollout 與等量專家樣本更新一次，過濾非有限值）、全域 500k 容量的策略回放緩衝區 [AmpReplayBuffer](../src/ssr_mjlab/models/amp.py#L398-L449)、跨卡不變的判別器更新排程（`amp_num_updates = 2`, 全域 `amp_batch_size = 4096`）、自第 0 輪即生效之論文風格權重（`w_s = 0.20`, `amp_style_warmup_iters = 0`，仍保留可選預熱參數）以及預設啟用的極簡任務對齊護欄（`amp_guardrails = True`：Table 6 全部 20 項原式不動、零手工步態項，僅加上乘法任務–風格門控與死區防停滯 `amp_lin_vel_guard` 切斷階前安全站停套利；傳入 `--amp-guardrails false` 可一鍵還原純 Table 6 消融）。
3. **與原論文 Table 11 的兩項明確工程差異**：
   - **`Slope` 坡度覆蓋**：堅持 100% 實體斜坡動捕（`-5.0° ~ +13.5°`），不對平地做人工傾角旋轉；`15°–20°` 陡坡課程由任務獎勵（`w_locomotion = 1.0`）與物理模擬自然外推。
   - **`Step / Discrete` 適度擴充**：原論文獨立 `Step` 僅約 `5.3 s`；為充分覆蓋 `Discrete` 地形 `5–20 cm` 高度課程，本資料集將 `Step` 擴充為 `6` 段（`59.84 s` 鏡像），結合 `KIT step_stones`（`10–12 cm`）與 `CMU/36` 真實離散木塊（`15–25 cm`），因此 `discrete/`（`192.0 s`）與共用 `Step` 的 `platform/`（`239.3 s`）總時長略高於 Table 11 原值。
4. **上半身運動幅度說明**：
   - 全部 70 段皆已篩選自然低垂貼身手臂（`w_lat <= 0.19 m`、`wrist_z` 明顯低於肩）；訓練開啟 `--use-amp true` 時仍受 `dof_deviation`、`orientation`、`ang_vel_xy`、`dof_vel`、`dof_torque`、`action_rate`、`smoothness` 共同約束（而 `no_amp_joint_posture` / `no_amp_upper_body_vel` 僅於 `use_amp=False` 啟用）。

---

## 4. 自動化審計結果（`audit_amp_dataset.py`）

執行 `./mjlab-env.sh run python scripts/audit_amp_dataset.py assets/amp_dataset` 結果：**`ok: true`、`0 errors`、`0 warnings`**，並通過 `MotionClipDataset(balanced_sampling=True)` + `TerrainMultiDiscriminatorAMP(normalize_obs=True)` 煙霧檢查、完整單元測試與 4-GPU 4096-env `--use-amp true` 實訓驗證：

| 地形 | `vx_p95` | 速度分帶 `[.15,.4) / [.4,.7) / >=.7` | 真實靜止占比 | 膝角 均值 / p10 / `<10°` | `mean_vy / wz` | 最大中位俯仰 | 最小中位高 | 最大 `dx` / `dz` | 最小 `dy` | 硬／軟限位越界率 | 最大關節速比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `slope` | `0.943 m/s` | `22.8% / 32.0% / 19.0%` | `1.62%` | `35.4° / 15.7° / 4.7%` | `0.0 / 0.0` | `15.6°`（+13.7° 陡坡） | `0.561 m` | `0.626 / 0.245 m` | `0.2259 m` | **`0.0 / 0.0`** | `0.772` |
| `stairs` | `0.926 m/s` | `43.8% / 26.3% / 15.0%` | `0.96%` | `41.3° / 14.2° / 5.7%` | `0.0 / 0.0` | `11.1°` | `0.560 m` | `0.626 / 0.284 m` | `0.2259 m` | **`0.0 / 0.0`** | `0.860` |
| `discrete` | `1.002 m/s` | `36.8% / 30.0% / 23.4%` | `0.51%` | `35.2° / 13.2° / 6.2%` | `0.0 / 0.0` | `6.3°` | `0.591 m` | `0.626 / 0.413 m` | `0.2259 m` | **`0.0 / 0.0`** | `0.860` |
| `gap` | `1.051 m/s` | `26.0% / 31.9% / 34.0%` | `0.86%` | `31.7° / 11.9° / 7.5%` | `0.0 / 0.0` | `6.8°` | `0.584 m` | `0.674 / 0.165 m` | `0.2259 m` | **`0.0 / 0.0`** | `0.701` |
| `platform` | `0.964 m/s` | `38.3% / 30.7% / 19.6%` | `0.45%` | `40.0° / 15.1° / 5.0%` | `0.0 / 0.0` | `11.9°` | `0.501 m` | `0.626 / 0.413 m` | `0.2185 m` | **`0.0 / 0.0`** | `0.860` |

---

## 5. 重建、審計、快速瀏覽與訓練指令

路徑自動解析順序：`--amass-root` > 環境變數 `AMASS_ROOT` > 與本倉庫同層之 `../AMASS` > `$HOME/RPL-Migration/AMASS`（`SMPLX_NEUTRAL.npz` 亦依 `--smplx-npz` > `SMPLX_NEUTRAL_NPZ` > `amass_root` 下自動定位），跨機開發無須寫死使用者路徑：

```bash
# 1. 從本地 AMASS SMPL-X N 重建完整 5 地形資料集（自動偵測 ../AMASS，約 75 秒）
./mjlab-env.sh run python scripts/build_amp_dataset.py --out-dir assets/amp_dataset
# 或於跨機環境透過環境變數／參數覆寫：
# AMASS_ROOT=/path/to/AMASS ./mjlab-env.sh run python scripts/build_amp_dataset.py --out-dir assets/amp_dataset

# 2. 自動化品質與物理一致性審計（預期 ok: true, 0 errors / 0 warnings）
./mjlab-env.sh run python scripts/audit_amp_dataset.py assets/amp_dataset

# 3. 互動式單視窗 MuJoCo 播放清單（熱鍵：←/→ 或 N/P 換片、R 重播、M 切鏡像、A 自動連播、Space 暫停、+/- 調速）
./mjlab-env.sh run python scripts/visualize_amp_clip.py assets/amp_dataset --unique --auto-advance --speed 1.5

# 4. 無頭極速輸出 8 類總覽連拍圖（約 5 秒）或單檔 1.5x 全集串燒 MP4
MUJOCO_GL=egl ./mjlab-env.sh run python scripts/visualize_amp_clip.py assets/amp_dataset \
  --unique --contact-sheets /tmp/amp_overview
MUJOCO_GL=egl ./mjlab-env.sh run python scripts/visualize_amp_clip.py assets/amp_dataset \
  --unique --reel /tmp/amp_all_70.mp4 --speed 1.5

# 5. 啟用 5 地形 Multi-Discriminator AMP 進行 4-GPU 完整訓練（預設訓練仍維持 --use-amp false）
./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 scripts/train.py \
  --num-envs 4096 --max-iterations 20000 \
  --use-amp true --amp-dataset-dir assets/amp_dataset \
  --log-dir runs/ssr_x2_4gpu_amp --run-name amp_amass_v3
# 若需對照 100% 純 Table 6 消融（無任務門控與防停滯護欄），附加：--amp-guardrails false
```
