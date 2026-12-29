# SSR-mjlab 5 地形 AMP 動作先驗資料集說明書

本文件記錄本專案（`SSR-mjlab`）針對 **AgiBot X2 Ultra（21 DoF, 50 Hz）** 所建置之 5 地形 Multi-Discriminator AMP 參考動作資料集 [assets/amp_dataset/](../assets/amp_dataset/)，對齊 [SSR_Paper.pdf](SSR_Paper.pdf) **Sec. 3.4（p. 6）**、**Table 8（p. 16）**、**Appendix A.8 Table 11（p. 17）** 與 **Appendix B.1（pp. 18–19）**。

---

## 1. 總覽與論文 Table 11 對照（PDF p. 17）

原論文（Appendix A.8, p. 17）結合私藏動捕與公開 AMASS 子集，共計 **`71` 段獨立片段 / `521 s`**，並跨地形重用平地與踏步片段。由於原論文未公開私藏動捕檔案，本專案全部採用本地驗證完畢之公開 **AMASS `SMPL-X N`（`KIT` `41` 段、`CMU` `25` 段、`ACCAD` `4` 段）+ `SMPLX_NEUTRAL.npz`**，共精選 **`70` 段獨立光學動捕（原始 `300.4 s`）**，並以精確 $C_2$ 矢狀面鏡像配對為 **`140` 檔（唯一鏡像總長 `600.8 s`，含跨地形重用磁碟總計 `15 MB`）**。

### 1.1 5 地形分配矩陣與時長對照（嚴格對齊 Table 11 勾選結構）

| 地形目錄 (`assets/amp_dataset/`) | `Forward` | `Backward` | `Turn` | `Slope` | `Stairs` | `Step` | `Gap` | `Platform` | 論文 Table 11 總時長 | 本專案檔數（含鏡像） | 本專案總時長 | 5 幀視窗數 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`slope/`** | ✓ | ✓ | ✓ | ✓ | | | | | `261.3 s` | `68` 檔 | **`278.28 s`** | `13,642` |
| **`stairs/`** | ✓ | | ✓ | | ✓ | | | | `295.8 s` | `68` 檔 | **`299.40 s`** | `14,698` |
| **`discrete/`** | ✓ | | ✓ | | | ✓ | | | `136.0 s` | `46` 檔 | **`192.00 s`** | `9,416` |
| **`gap/`** | ✓ | | ✓ | | | | ✓ | | `174.5 s` | `46` 檔 | **`180.32 s`** | `8,832` |
| **`platform/`** | ✓ | | ✓ | | | ✓ | | ✓ | `181.6 s` | `60` 檔 | **`239.28 s`** | `11,724` |

### 1.2 8 類獨立動作子集統計

| 動作子集 | 獨立段數 | 原始時長 | $C_2$ 鏡像後時長 | 來源分布 | 涵蓋物理特徵與用途 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`Forward`** | `10` | `36.10 s` | `72.20 s` | `CMU 7` / `KIT 2` / `ACCAD 1` | 平地直行 `0.45–1.15 m/s`，涵蓋慢／中／快走，已校正動捕棚 `< 2.5°` 地板微傾 |
| **`Turn`** | `7` | `29.98 s` | `59.96 s` | `KIT 6` / `ACCAD 1` | `45° / 90° / 180°` 步行轉彎與圓周步行，零側向蟹行跨步 |
| **`Backward`** | `6` | `24.60 s` | `49.20 s` | `KIT 4` / `ACCAD 2` | 平地後退步行 `-0.44 ~ -0.94 m/s`（依 Table 11 僅配置於 `slope/`） |
| **`Slope`** | `11` | `48.46 s` | `96.92 s` | `CMU/74 6` / `KIT 5` | 100% 實體斜坡動捕：上坡 `+4.8° ~ +13.5°`、下坡 `-4.7° ~ -5.0°`，零人工旋轉 |
| **`Stairs`** | `17` | `83.62 s` | `167.24 s` | `KIT 17`（上 `7` / 下 `7` / 上下連續 `3`） | 階高 `15–21 cm`、100% 無扶手自然垂擺雙臂（已剔除全部扶欄杆片段） |
| **`Step`** | `6` | `29.92 s` | `59.84 s` | `KIT 2` / `CMU/36 4` | 低踏石（`KIT 10–12 cm`）＋ 中高離散木塊（`CMU/36 15–25 cm`），覆蓋 `Discrete` 課程 `5–20 cm` 高度 |
| **`Gap`** | `6` | `24.08 s` | `48.16 s` | `KIT 5` / `CMU/08 1` | 單腳主導直立大跨步（`dx = 0.65–0.68 m`, `dz <= 0.17 m`, `flight = 0.00 s`），非跳躍、非跨欄 |
| **`Platform`** | `7` | `23.64 s` | `47.28 s` | `CMU/15,40,41` 精切 | 純單腳 `31–33 cm` 高抬膝直上＋屈膝緩衝直下（`flight = 0.00 s`），零跳箱、零寬甩臂 |
| **獨立合計** | **`70`** | **`300.40 s`** | **`600.80 s`** | **`KIT 41` / `CMU 25` / `ACCAD 4`** | 完整單段來源、裁切時間窗與追蹤指標詳見 [manifest.json](../assets/amp_dataset/manifest.json) |

---

## 2. 63 維格式規格與原生 MuJoCo 重定向流程

### 2.1 63 維 AMP 單幀格式（50 Hz）

每個 `.npz` 儲存鍵值 `frames`（`shape = (T, 63)`, `dtype = float32`, `dt = 0.02 s`）以及來源中繼資料（`source_file`, `start_s`, `end_s`, `slope_deg`），向量順序與 [observations.py](../src/ssr_mjlab/tasks/observations.py#L144-L157) `compute_amp_frame` 嚴格逐維對齊（右先左後、底座座標系、原始未縮放物理量；判別器取 5 幀歷史共 `315` 維）：

`[g_b(3), v_b(3), omega_b(3), q(21), dq(21), p_rh(3), p_lh(3), p_rf(3), p_lf(3)]`

### 2.2 全身 IK 重定向管線（[retarget_amass_to_x2.py](../scripts/retarget_amass_to_x2.py)）

- **零人工改寫擺動軌跡**：以純 PyTorch/NumPy `FastSmplxFK` 計算 22 關節世界位置與旋轉，重採樣至 50 Hz（線性位置插值 + $SO(3)$ `Slerp`），再於原生 MuJoCo（`build_x2_ultra_spec()`）以解析 Jacobian（`mj_jacBody` / `mj_jacSite`）執行阻尼最小二乘（LM）全身 IK。
- **解剖與幾何精確對齊**：
  1. **雙髖中點對應骨盆**：校正 SMPL-X `pelvis` 高於雙髖約 `10 cm` 的偏差，以 `s_leg = L_leg_x2 / L_leg_human`（X2 實測腿長 `0.6023 m`、踝至足底 `0.0732 m`）等比縮放，保持自然中位底座高 `0.58–0.65 m`（對齊 `h_b^tar = 0.64 m`）。
  2. **二連桿平面投影強膝部導引**：保留真實人類 `hip–knee–ankle` 擺動平面並以 X2 實測大腿／小腿長（`0.320 m / 0.282 m`）解析投影膝關節目標，杜絕直腿奇異與內外八膝扭轉。
  3. **髖寬側向適配 + 輕量支撐足 XY 錨定**：自動補償 X2 較寬髖距（`0.274 m`）並保護足橫距下限（`min_foot_dy = 0.255 m`，確保最終 `min_feet_dy_m >= 0.221 m`）；僅於支撐期做小幅 XY 錨定（上限 `3.5 cm`）消除足底滑移，完全保留原始擺動弧線。
  4. **平地動捕棚地板剛體調平（`< 2.5°`）**：對平地類片段（`Forward / Backward / Turn / Gap`）沿行進主軸擬合地板微傾（例如 `CMU/07,08` 實驗室約 `1.0°–1.2°` 標定誤差），施加單一剛體旋轉使地面精確水平（`dr_z = 0.00 m`），不影響實體斜坡段。
  5. **單段剛體腳踝校準**：移除 AMASS MoSh 固定約 `-8°~-12°` 鞋底標記偏角，同時 100% 保留真實腳跟著地、腳尖離地與實體斜坡貼合角（實測全 11 檔斜坡支撐足與坡面誤差 `< 0.5°`）。
  6. **雙臂肢段向量重定向與 $C_2$ 鏡像**：以 X2 實際肩關節為基準沿人類上臂／前臂單位向量追蹤，搭配 `waist_yaw` 追蹤肩髖反相轉動；平滑後重新跑 `mj_kinematics` 與精確 $SO(3)$ log-map 微分匯出 63 維向量，再由 `mirror_amp_frame` ([symmetry.py](../src/ssr_mjlab/models/symmetry.py#L189-L204)) 生成精確鏡像配對。

---

## 3. 嚴格品質篩選準則與論文對照差異

1. **嚴格遵守動作物理語義（對應論文 Fig. 1, Table 1, Table 6）**：
   - `Gap` 為單腳主導直立大跨步、`Platform` 為單腳高抬膝邁上／緩衝邁下，全集 **0 雙腳跳躍（`flight = 0.00 s`）**、**0 側向蟹行**、**0 高速衝刺**。
   - 主動剔除視覺與幾何排雷出的瑕疵候選：`CMU/141_09`（高抬腿跨高欄 `dz = 0.50 m`）、`CMU/141_08`（寬擺臂離群片 `w_lat = 0.34 m, tilt = 26°`）、`KIT/183 & 423` 部分隱形扶欄杆上樓檔、`KIT/12/WalkingStraightBackwards10`（動捕毛刺）。
2. **為何離線包含 $C_2$ 鏡像檔**：
   - [ppo_ssr.py](../src/ssr_mjlab/learning/ppo_ssr.py#L390-L508) 的 AMP 更新段與 [MotionClipDataset](../src/ssr_mjlab/models/amp.py#L255-L395) 採用非等變 MLP 判別器且不做線上鏡像；預存精確鏡像對可保證 5 地形皆嚴格滿足 `mean_vy = 0.0`、`mean_wz = 0.0`，避免真實人類慣用腳偏置與 SSR 的 $C_2$ 對稱策略訓練衝突。
   - 訓練時預設啟用 DDP 同步 `AmpObsNormalizer`（每輪以新 rollout 與等量專家樣本更新一次，過濾非有限值）、全域 500k 容量的策略回放緩衝區 [AmpReplayBuffer](../src/ssr_mjlab/models/amp.py#L398-L449) 以及跨卡不變的更新排程（`amp_num_updates = 4`, 全域 `amp_batch_size = 4096`，避免單卡與 4 卡 DDP 判別器更新頻率不一致或過擬合）。
3. **與原論文 Table 11 的兩項明確工程差異**：
   - **`Slope` 坡度覆蓋**：堅持 100% 實體斜坡動捕（`-5.0° ~ +13.5°`），不對平地做人工傾角旋轉；`15°–20°` 陡坡課程由任務獎勵（`w_locomotion = 1.0`）與物理模擬自然外推。
   - **`Step / Discrete` 適度擴充**：原論文獨立 `Step` 僅約 `5.3 s`；為充分覆蓋 `Discrete` 地形 `5–20 cm` 高度課程，本資料集將 `Step` 擴充為 `6` 段（`59.84 s` 鏡像），結合 `KIT step_stones`（`10–12 cm`）與 `CMU/36` 真實離散木塊（`15–25 cm`），因此 `discrete/`（`192.0 s`）與共用 `Step` 的 `platform/`（`239.3 s`）總時長略高於 Table 11 原值。
4. **上半身運動幅度說明**：
   - 全部 70 段皆已篩選自然低垂貼身手臂（`w_lat <= 0.19 m`、`wrist_z` 明顯低於肩）；訓練開啟 `--use-amp true` 時仍受 `dof_deviation`、`orientation`、`ang_vel_xy`、`dof_vel`、`dof_torque`、`action_rate`、`smoothness` 共同約束（而 `no_amp_joint_posture` / `no_amp_upper_body_vel` 僅於 `use_amp=False` 啟用）。

---

## 4. 自動化審計結果（`audit_amp_dataset.py`）

執行 `./mjlab-env.sh run python scripts/audit_amp_dataset.py assets/amp_dataset` 結果：**`ok: true`、`0 errors`、`0 warnings`**，並通過 `MotionClipDataset(balanced_sampling=True)` + `TerrainMultiDiscriminatorAMP(normalize_obs=True)` 煙霧檢查及 GPU 10-iter `--use-amp true` 實訓驗證：

| 地形 | `vx_p95` | `mean_vy / mean_wz` | 最大中位俯仰 | 最小中位底座高 | 最大足跨距 `dx` / 腳高差 `dz` | 最小足橫距 `dy` | 關節越界率 | 最大關節速比 | `max_g_norm_err` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `slope` | `1.023 m/s` | `0.0 / 0.0` | `13.4°` | `0.592 m` | `0.622 m` / `0.246 m` | `0.2211 m` | `0.0` | `0.814` | `0.0` |
| `stairs` | `1.014 m/s` | `0.0 / 0.0` | `6.7°` | `0.586 m` | `0.622 m` / `0.286 m` | `0.2211 m` | `0.0` | `0.814` | `0.0` |
| `discrete` | `1.062 m/s` | `0.0 / 0.0` | `6.3°` | `0.601 m` | `0.622 m` / `0.415 m` | `0.2211 m` | `0.0` | `0.980` | `0.0` |
| `gap` | `1.082 m/s` | `0.0 / 0.0` | `6.8°` | `0.597 m` | `0.680 m` / `0.164 m` | `0.2211 m` | `0.0` | `0.814` | `0.0` |
| `platform` | `1.038 m/s` | `0.0 / 0.0` | `11.9°` | `0.510 m` | `0.622 m` / `0.431 m` | `0.2211 m` | `0.0` | `0.980` | `0.0` |

---

## 5. 重建、審計、快速瀏覽與訓練指令

```bash
# 1. 從本地 AMASS SMPL-X N 重建完整 5 地形資料集（約 55 秒）
./mjlab-env.sh run python scripts/build_amp_dataset.py \
  --amass-root /home/ubuntu/RPL-Migration/AMASS \
  --out-dir assets/amp_dataset

# 2. 自動化品質與物理一致性審計（預期 0 errors / 0 warnings）
./mjlab-env.sh run python scripts/audit_amp_dataset.py assets/amp_dataset

# 3. 互動式單視窗 MuJoCo 播放清單（熱鍵：←/→ 或 N/P 換片、R 重播、M 切鏡像、A 自動連播、Space 暫停、+/- 調速）
./mjlab-env.sh run python scripts/visualize_amp_clip.py assets/amp_dataset --unique --auto-advance --speed 1.5

# 4. 無頭極速輸出 8 類總覽連拍圖（約 12 秒）或單檔 1.5x 全集串燒 MP4
MUJOCO_GL=egl ./mjlab-env.sh run python scripts/visualize_amp_clip.py assets/amp_dataset \
  --unique --contact-sheets /tmp/amp_overview
MUJOCO_GL=egl ./mjlab-env.sh run python scripts/visualize_amp_clip.py assets/amp_dataset \
  --unique --reel /tmp/amp_all_70.mp4 --speed 1.5

# 5. 啟用 5 地形 Multi-Discriminator AMP 進行 4-GPU 完整訓練（預設訓練仍維持 --use-amp false）
./mjlab-env.sh run torchrun --standalone --nproc-per-node=4 scripts/train.py \
  --num-envs 4096 --max-iterations 20000 \
  --use-amp true --amp-dataset-dir assets/amp_dataset \
  --log-dir runs/ssr_x2_4gpu_amp --run-name amp_amass_v1
```
