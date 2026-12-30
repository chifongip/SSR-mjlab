# SSR (CoRL 2026) RL Task Setup 與論文差異／未明示參數說明書

本文件詳細列出 [SSR_Paper.pdf](SSR_Paper.pdf)（*SSR: Scaling Surefooted and Symmetric Humanoid Traversal Toward the Open World*, CoRL 2026）在本專案（`SSR-mjlab`）中之 **完整 RL Task Setup**，並明確記錄 **本專案與論文的差異處** 及 **針對論文未明確定義參數的工程選擇與依據**。

---

## 第一部分：完整 RL Task Setup（與論文逐項對照）

### 1. 機器人、關節順序、PD 增益與動作空間（Appendix B.1 & Table 14）

- **機器人基礎模型**：AgiBot X2 Ultra（來源：[x2_ultra.xml](../assets/robots/x2_ultra/x2_ultra.xml) 與 [x2_ultra_simple_collision.urdf](../assets/robots/x2_ultra/x2_ultra_simple_collision.urdf)）。
- **物理與控制頻率**：物理步長 `physics_dt = 0.005 s`、降採樣 `decimation = 4` → **策略控制頻率 `50 Hz`（`step_dt = 0.02 s`）**。
- **預設站姿 $\theta^{\text{def}}$**：嚴格採用 [x2_constants.py](x2_constants.py) 之 `HOME_KEYFRAME`（骨盆初始高度 `0.68 m`）。
- **21-DoF 規範關節排序（右腿 → 左腿 → 腰偏航 → 右臂 → 左臂）與官方限位／Table 14 控制參數**：

| 索引 | 關節名稱（X2 Ultra） | 旋轉軸 | 鏡像符號 | 位置下限 / 上限 (rad) | 力矩上限 $\tau^{\max}$ (Nm) | 速度上限 $\dot{\theta}^{\max}$ (rad/s) | $\theta^{\text{def}}$ (rad) | $K_p$ | $K_d$ | Action Scale $s_a$ |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `right_hip_pitch_joint` | `+Y` | `+1` | `-2.704` / `+2.556` | `120.0` | `11.936` | `-0.10` | `120` | `4.0` | `0.25` |
| 1 | `right_hip_roll_joint` | `+X` | `-1` | `-2.906` / `+0.235` | `120.0` | `11.936` | `0.00` | `100` | `2.0` | `0.25` |
| 2 | `right_hip_yaw_joint` | `+Z` | `-1` | `-3.6041` / `+1.8588` | `120.0` | `11.936` | `0.00` | `100` | `2.0` | `0.25` |
| 3 | `right_knee_joint` | `+Y` | `+1` | `0.000` / `+2.4073` | `120.0` | `11.936` | `+0.30` | `120` | `4.0` | `0.25` |
| 4 | `right_ankle_pitch_joint` | `+Y` | `+1` | `-0.803` / `+0.453` | `36.0` | `13.088` | `-0.20` | `40` | `2.0` | `0.25` |
| 5 | `right_ankle_roll_joint` | `+X` | `-1` | `-0.2967` / `+0.2967` | `24.0` | `15.077` | `0.00` | `20` | `1.0` | `0.25` |
| 6 | `left_hip_pitch_joint` | `+Y` | `+1` | `-2.704` / `+2.556` | `120.0` | `11.936` | `-0.10` | `120` | `4.0` | `0.25` |
| 7 | `left_hip_roll_joint` | `+X` | `-1` | `-0.235` / `+2.906` | `120.0` | `11.936` | `0.00` | `100` | `2.0` | `0.25` |
| 8 | `left_hip_yaw_joint` | `+Z` | `-1` | `-1.8588` / `+3.6041` | `120.0` | `11.936` | `0.00` | `100` | `2.0` | `0.25` |
| 9 | `left_knee_joint` | `+Y` | `+1` | `0.000` / `+2.4073` | `120.0` | `11.936` | `+0.30` | `120` | `4.0` | `0.25` |
| 10 | `left_ankle_pitch_joint` | `+Y` | `+1` | `-0.803` / `+0.453` | `36.0` | `13.087` | `-0.20` | `40` | `2.0` | `0.25` |
| 11 | `left_ankle_roll_joint` | `+X` | `-1` | `-0.2967` / `+0.2967` | `24.0` | `15.077` | `0.00` | `20` | `1.0` | `0.25` |
| 12 | `waist_yaw_joint` | `+Z` | `-1` | `-3.430` / `+2.2078` | `120.0` | `11.936` | `0.00` | `100` | `3.0` | `0.20` |
| 13 | `right_shoulder_pitch_joint` | `+Y` | `+1` | `-3.080` / `+2.040` | `36.0` | `13.088` | `+0.35` | `30` | `1.0` | `0.20` |
| 14 | `right_shoulder_roll_joint` | `+X` | `-1` | `-3.0456` / `+0.061` | `36.0` | `13.088` | `-0.10` | `30` | `1.0` | `0.20` |
| 15 | `right_shoulder_yaw_joint` | `+Z` | `-1` | `-2.556` / `+2.556` | `24.0` | `15.077` | `0.00` | `30` | `1.0` | `0.20` |
| 16 | `right_elbow_joint` | `+Y` | `+1` | `-2.3556` / `0.000` | `24.0` | `15.077` | `-0.87` | `30` | `1.0` | `0.20` |
| 17 | `left_shoulder_pitch_joint` | `+Y` | `+1` | `-3.080` / `+2.040` | `36.0` | `13.088` | `+0.35` | `30` | `1.0` | `0.20` |
| 18 | `left_shoulder_roll_joint` | `+X` | `-1` | `-0.061` / `+3.0456` | `36.0` | `13.088` | `+0.10` | `30` | `1.0` | `0.20` |
| 19 | `left_shoulder_yaw_joint` | `+Z` | `-1` | `-2.556` / `+2.556` | `24.0` | `15.077` | `0.00` | `30` | `1.0` | `0.20` |
| 20 | `left_elbow_joint` | `+Y` | `+1` | `-2.3556` / `0.000` | `24.0` | `15.077` | `-0.87` | `30` | `1.0` | `0.20` |

- **已排除／固定合併之 10 個關節**：
  - 頭部 2 關節：`head_yaw_joint`、`head_pitch_joint` → 合併至 `torso_link`。
  - 腰部 2 關節：`waist_pitch_joint`、`waist_roll_joint` → 合併至 `torso_link`。
  - 雙手腕 6 關節：`{left,right}_wrist_{yaw,pitch,roll}_joint` → 合併至 `{left,right}_elbow_link`。

---

### 2. 觀測空間與對稱算子（Sec. 3.1, 3.3, 3.4 & Appendix B.1）

| 觀測張量 | 維度 | 組成成分與座標系 | 鏡像算子（Table 12） |
| :--- | :---: | :--- | :--- |
| **單幀本體感覺** $o^p_t$ | `72` | $\omega_t\cdot 0.25(3), g_t(3), u_t\odot[2,2,0.25](3), (\theta_t-\theta^{\text{def}})(21), \dot{\theta}_t\cdot 0.05(21), a_{t-1}(21)$（底座座標系） | $M_p(o^p_t)$：$\omega\odot[-1,1,-1]$、$g\odot[1,-1,1]$、$u\odot[1,-1,-1]$、$F(\theta-\theta^{\text{def}}), F(\dot{\theta}), F(a_{t-1})$（因 $F(\theta^{\text{def}})=\theta^{\text{def}}$ 嚴格等變） |
| **歷史本體感覺** $o^p_{t-h+1:t}$ | `5 × 72` | 過去 $h=5$ 幀 $o^p$ 堆疊；經 $T(\cdot)$ 重組為 $[\bar{o}^p_{t,L}, \bar{o}^p_{t,R}]^\top \in \mathbb{R}^{84\times 5}$ | 在 $T(\cdot)$ 表示下簡化為左右半通道互換 $M_c$ |
| **深度影像** $I_t$ | `1 × 36 × 36` | 腰部 `waist_yaw_link` D435i（俯角 `50°`、`d∈[0.1, 3.0] m` 正規化 `[0, 1]`） | $M_{2D}(I_t)$：沿寬度軸水平翻轉 |
| **Actor 輸入** $o^a_t$ | `123` | $[o^p_t(72),\ \hat{v}_t(3),\ \hat{z}_t(48)]$（其中 $\hat{z}_t = [\hat{z}^f_t(16), \hat{z}^b_t(16), \hat{z}^p_t(16)]$） | $M_o(o^a_t) = [M_p o^p_t,\ \hat{v}_t\odot s_y,\ M_c\hat{z}^f_t,\ M_c\hat{z}^b_t,\ M_c\hat{z}^p_t]$ |
| **特權狀態** $s_t$ | `375` | $[o^p_t(72), v_t(3), v^f_t(6), c_t(2), p^h_t(6), p^f_t(6), H^b_t(180), H^f_t(100)]$ | $M_s(s_t)$：左右手足交換並反號 y；$H^b_t$ 翻轉；左右足 $H^f_t$ 交換並翻轉 |
| **AMP 單幀狀態** $s^{\text{amp}}_t$ | `63` | $[g_t(3), v_t(3), \omega_t(3), \theta_t(21), \dot{\theta}_t(21), p^h_t(6), p^f_t(6)]$（未縮放原始物理量；取過去 5 幀 $\psi_t \in \mathbb{R}^{315}$） | $M_{\text{amp}}(s^{\text{amp}}_t)$：依 $s_y, s_\omega, F, \text{左右手足交換}$ 鏡像（停用時可不更新） |

- **底座高度圖 $H^b_t$ (`18×10 = 180`)**：在底座 yaw 對齊水平座標系下，間距 `0.10 m`、$x \in [-0.50, 1.20]\text{ m}$（18 點）、$y \in [-0.45, 0.45]\text{ m}$（10 點），套用原版 `legged_gym` 標準置中、裁切與縮放 $\text{clip}(z_{\text{base}} - z_{\text{terrain}}(x, y) - h_b^{\text{tar}}, -1, 1) \times 5.0 \in [-5, 5]$（嚴格保持 $M_{2D}$ 翻轉對稱，提升編碼器地形重建損失權重 `25×` 並阻擋離群尖峰）。
- **足底高度圖 $H^f_t$ (`2×10×5 = 100`)**：每腳以其 `ankle_roll_link` 足底中心（`x_offset=+0.038 m`）周圍 `22.5 cm × 10 cm` 區域每 `2.5 cm` 採樣（`10×5 = 50` 點），依足部 yaw 對齊並套用相同裁切與縮放 $\text{clip}(z_{\text{sole}} - z_{\text{terrain}}(x, y), -1, 1) \times 5.0 \in [-5, 5]$。

---

### 3. 地形課程與兩階段指令空間（Appendices A.1 & A.2）

#### 3.1 地形參數（Table 3, 每個地塊 `8 m × 4 m`, 5 大類 / 7 欄 × 20 等級）
- **7 欄圖集排列與環境分配比例**（`terrain_proportions = (0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2)`，五大語義類各精確佔 `20%`）：`slope_smooth`（上凸平滑，10%）、`slope_rough`（下凹粗糙，10%）、`stairs_up`（先上後下，10%）、`stairs_down`（先下後上，10%）、`discrete`（20%）、`gap`（20%）、`platform`（20%）。

| 地形類型 | 控制參數 | 等級 0 → 等級 19 範圍 | 課程升／降級規則（Rudin `[53]`） |
| :--- | :--- | :--- | :--- |
| **Slope（斜坡）** | 坡度傾角 / 粗糙振幅 | `[0, 20]°`；`slope_smooth` 上凸平滑、`slope_rough` 下凹粗糙（`±[1.0, 2.5] cm` 凸楔塊網格） | Episode 結束時沿出生方向 `spawn_dir` 之有號位移 $> 4.0\text{ m}$ 升級；$< 0.5 \times \text{expected\_dist}$ 降級；中途重採樣鎖定同向；突破 Level 19 後進入全向隨機模式 |
| **Stairs（樓梯）** | 踏步長度 / 階高 | `L ∈ [0.25, 0.40] m`, `H ∈ [0.05, 0.20] m`；`stairs_up` 先上後下、`stairs_down` 先下後上（`floor_depth = -2.0 m`） | 同上 |
| **Discrete（離散方塊）** | 障礙物高度 | `H ∈ [0.05, 0.20] m` | 同上 |
| **Gap（溝壑）** | 溝寬 / 溝深 | `W ∈ [0.10, 0.80] m`, `D ∈ [0.30, 0.60] m` | 同上 |
| **Platform（高台）** | 高台高度 | `H ∈ [0.05, 0.40] m` | 同上 |

#### 3.2 兩階段指令採樣（Tables 4 & 5）
- **階段一（課程中與結構化障礙地形內，世界 `+x` 直行穿越，Table 4）**：保留 `zero_cmd_prob = 0.05` 作為明確站立回合；其餘非站立回合自 `[ZERO_CMD_EPS=0.15, max]` 採樣前進速度（消除 `(0, 0.15]` 觀測與獎勵判定矛盾區），投影至底座座標系產生 $(v_x^{\text{cmd}}, v_y^{\text{cmd}})$，並以航向誤差比例計算 $\omega_z^{\text{cmd}}$（裁切至 $[-1.0, 1.0]\text{ rad/s}$）：
  - `Slope`: 前進速度大小 $\mathcal{U}(0.15, 1.0)\text{ m/s}$（正負雙向；中途重採樣鎖定同向），目標航向 $\mathcal{U}(-80^\circ, 80^\circ)$
  - `Stairs, Discrete`: 前進速度 $\mathcal{U}(0.15, 1.2)\text{ m/s}$，目標航向 $\mathcal{U}(-30^\circ, 30^\circ)$
  - `Gap, Platform`: 前進速度 $\mathcal{U}(0.15, 1.2)\text{ m/s}$，目標航向 $\mathcal{U}(-15^\circ, 15^\circ)$
- **階段二（清除最高難度並走出地形區，或已通關且位於連續 `Slope` 地形時，底座座標系全向採樣，Table 5）**：
  - 訓練與評測圖集四邊統一設 `border_width = 15.0 m` 平坦邊界（維持 4 個平坦 box，零額外碰撞體），同時容納通關 level 19 走出 `+X` 後的 Stage-2 全向運動、row 0–1 斜坡倒走與最外側欄位（`slope_smooth`、`platform`）側向／轉向運動而不誤觸越界；結構化障礙區（`stairs / discrete / gap / platform`）內即使已通關仍維持階段一前向指令，避免前向深度相機盲目倒走。
  - 前向速度 $v_x^{\text{cmd}} \sim \mathcal{U}(-1.0, 1.0)\text{ m/s}$、側向速度 $v_y^{\text{cmd}} \sim \mathcal{U}(-0.4, 0.4)\text{ m/s}$、偏航角速度 $\omega_z^{\text{cmd}} \sim \mathcal{U}(-1.2, 1.2)\text{ rad/s}$（若 $\|u_t\|_2 \le 0.15$ 則歸零為明確站立）。

---

### 4. 完整獎勵函數（Tables 6 & 7，全部 20 + 2 項）

尺度參數（Table 7，含 X2 Ultra 站高校準）：$\sigma_v=0.25,\ \sigma_\omega=0.25,\ \sigma_g=0.01,\ \sigma_h=0.01,\ \sigma_d=0.03,\ \sigma_f=0.0625,\ \epsilon=0.15,\ h_b^{\text{tar}}=0.64\text{ m},\ t_{\text{air}}^{\text{tar}}=0.4\text{ s},\ d_y^{\min}=0.22\text{ m},\ N=21$。

| 獎勵類別 / 名稱 | 數學表達式 | 權重 |
| :--- | :--- | :---: |
| **(a) Locomotion Reward $r^l$** | **Multi-Critic 優勢權重：$w_l = 1.0$** | |
| 1. Linear Velocity Tracking | $\exp(-\|v_{xy} - v_{xy}^{\text{cmd}}\|_2^2 / \sigma_v)$ | `1.0` |
| 2. Angular Velocity Tracking | $\exp(-(\omega_{\text{yaw}} - \omega_{\text{yaw}}^{\text{cmd}})^2 / \sigma_\omega)$ | `0.8` |
| 3. Orientation | $\exp(-\|g_{xy}\|_2^2 / \sigma_g)$ | `0.5` |
| 4. Angular Velocity (xy) | $\exp(-\|\omega_{xy}\|_2^2 / \sigma_\omega)$ | `0.25` |
| 5. Base Height | $\exp(-(h_b - h_b^{\text{tar}})^2 / \sigma_h)$（非 Gap 地形 $z_{\text{ref}} = \frac{1}{2}(z_{\text{terrain}}(p^f_R) + z_{\text{terrain}}(p^f_L))$，Gap 採 `gap_ref_z`） | `0.4` |
| 6. Action Rate | $\frac{1}{N}\|a_t - a_{t-1}\|_2^2$ | `-0.12` |
| 7. Smoothness | $\frac{1}{N}\|a_t - 2a_{t-1} + a_{t-2}\|_2^2$ | `-0.06` |
| 8. DoF Velocity | $\frac{1}{N}\|\dot{\theta} / \dot{\theta}^{\max}\|_2^2$ | `-0.96` |
| 9. DoF Torque | $\frac{1}{N}\|\tau / \tau^{\max}\|_2^2$ | `-0.6` |
| 10. DoF Deviation | $\frac{1}{N}\|\theta - \theta^{\text{def}}\|_1$ | `-1.8` |
| 11. DoF Position Limits | $\frac{1}{N}\|\mathbb{1}(\theta \notin [\theta^{\min}, \theta^{\max}])\|_1$ | `-1.5` |
| 12. DoF Velocity Limits | $\frac{1}{N}\|\mathbb{1}(|\dot{\theta}| > \dot{\theta}^{\max})\|_1$ | `-6.0` |
| 13. DoF Torque Limits | $\frac{1}{N}\|\mathbb{1}(|\tau| > \tau^{\max})\|_1$ | `-6.0` |
| 14. Stand Still | $\frac{1}{N}\|\theta - \theta^{\text{def}}\|_1 \cdot \mathbb{1}(\|u_t\|_2 \le \epsilon)$ | `-0.12` |
| 15. Single Support | $\mathbb{1}\big[\|u_t\|_2 \le \epsilon \vee \exists t'\in [t-0.2\text{ s}, t]\text{ s.t. } n_{t'}^{\text{con}} = 1\big]$ | `0.2` |
| 16. Impact Velocity | $\sum_{i=1}^2 (v_{z,i}^f)^2 \cdot c_i$ | `-1.3` |
| 17. Contact Slippage | $\sum_{i=1}^2 \|v_{xy,i}^f\|_2^2 \cdot c_i$ | `-0.2` |
| 18. Feet Air Time | `use_amp=True`：論文原式 $\sum_{i=1}^2 \max(t_{\text{air}, i} - t_{\text{air}}^{\text{tar}}, 0)\cdot c_i^{\text{first}}$（`-2.0`）；<br>`use_amp=False`：防跳寬平頂單支撐獎勵＋上界騰空＋雙足騰空＋短擺動落地懲罰 $0.35\,\text{clip}(\frac{t_{\text{air}}-0.12}{0.10}, 0, 1)\,p_{\text{move}}\,\mathbb{1}[n^{\text{con}}=1 \wedge \|u_t\|_2>\epsilon \wedge 0.12<t_{\text{air}}<0.70 \wedge t_{\text{stance}}<1.20] - 2.0\sum_{i=1}^2\max(t_{\text{air}, i}^{\text{cur}} - 0.70, 0) - 0.80\,\mathbb{1}[n^{\text{con}}=0 \wedge \text{has\_contact}] - 2.5\sum_{i=1}^2 c_i^{\text{first}}\,\mathbb{1}[\|u_t\|_2>\epsilon \wedge t_{\text{air},i}>0 \wedge \text{has\_contact}_i]\,\max(1 - t_{\text{air},i}/0.22, 0)^2$ | `-2.0` / 見式 |
| 19. Feet Stumble | $\sum_{i=1}^2 \mathbb{1}(\|F_{xy,i}^f\|_2 > 3|F_{z,i}^f|)$ | `-2.0` |
| 20. Feet Lateral Distance | `use_amp=True`：$\exp(\min(d_y - d_y^{\min}, 0) / \sigma_d)$（`0.08`）；<br>`use_amp=False`：$0.08\exp(\min(d_y - d_y^{\min}, 0) / \sigma_d) - 25.0\max(d_y^{\min} - d_y, 0)^2$ | `0.08` / 見式 |
| *20a. No-AMP Fine Lin Vel & Anti-Stall*（僅 `use_amp=False`） | $0.50\exp(-\|v_{xy} - v_{xy}^{\text{cmd}}\|_2^2 / 0.08) - 0.60\max\!\big(\frac{0.60 - p_{\text{lin}}}{0.60}, 0\big)\cdot \mathbb{1}(\|v_{xy}^{\text{cmd}}\|_2 > \epsilon)$ | 見式 |
| *20b. No-AMP Joint Posture*（僅 `use_amp=False`） | $-\sum_{j \in \text{waist, arms}} w_j^{\text{pose}} (\theta_j - \theta_j^{\text{def}})^2 - \frac{1.2}{1 + 2(\omega_{\text{yaw}}^{\text{cmd}})^2}\sum_{j \in \text{hip\_yaw}} (\theta_j - \theta_j^{\text{def}})^2 - 0.3\sum_{j \in \text{hip\_roll}} (\theta_j - \theta_j^{\text{def}})^2$（`waist_yaw=2.0`, `shoulder_pitch=0.4`, 其餘臂關節 `0.8`，C2 嚴格對稱） | 見式 |
| *20c. No-AMP Upper-Body Vel*（僅 `use_amp=False`） | $-\sum_{j \in \text{waist, arms}} w_j^{\text{vel}} \dot{\theta}_j^2$（`waist_yaw=0.04`, 臂關節 `0.005`，C2 嚴格對稱） | 見式 |
| *20d. No-AMP Foot Clearance*（僅 `use_amp=False`） | $-0.25\sum_{i=1}^2 \max(1 - h_{\text{sole,min}, i} / 0.05, 0)^2 \cdot \min(\|v_{xy,i}^f\|_2, 2.0) \cdot \mathbb{1}(\neg c_i \wedge \|u_t\|_2 > \epsilon)$（無狀態單側水平足速加權三點最低淨空：`h_sole_min = min(腳跟, 中心, 腳尖)`，前後球心距足心 `±0.094 m`, `r = 0.015 m`，取代 AMP 擺動放平腳掌先驗） | `-0.25` |
| *20e. AMP Task-Alignment Guardrail*（僅 `use_amp=True & amp_guardrails=True`） | $0.30\exp(-\|v_{xy} - v_{xy}^{\text{cmd}}\|_2^2 / 0.08) - 0.60\max\!\big(\frac{0.50 - p_{\text{lin}}}{0.50}, 0\big)\cdot \mathbb{1}(\|v_{xy}^{\text{cmd}}\|_2 > \epsilon)$（零手工步態項、嚴格 $C_2$ 對稱；正常行走 $p_{\text{lin}} \ge 0.50$ 零停滯懲罰；`--amp-guardrails false` 可關閉） | 見式 |
| **(b) Foothold Reward $r^f$** | **Multi-Critic 優勢權重：$w_f = 0.25$** | |
| 21. Imagined Foothold Guidance | $\exp\!\big(-(\sum_{i=1}^2 \tilde{\rho}_{i,t})^2 / \sigma_f\big)$（Slope 地形強制 $\tilde{\rho}_{i,t}=0,\ r^f_t=1$） | `1.0` |
| **(c) Style Reward $r^s$** | **Multi-Critic 優勢權重：$w_s = 0.2$（`use_amp=False` 時為 `0.0`）** | |
| 22. AMP | $\max[0,\ 1 - 0.25(D_i(\psi_t)-1)^2] \cdot g_t$（`amp_guardrails=True` 時 $g_t = 1.0$ 若 $\|u_t\|_2 \le \epsilon$，否則 $g_t = 0.25 + 0.75\,p_{\text{move}}$；`--amp-guardrails false` 還原無門控 $g_t = 1.0$；`use_amp=False` 時恆為 `0`） | `1.0` |

---

### 5. Domain Randomization 與終止條件（Tables 10 & Appendix A.7）

- **動力學隨機化（Table 10）**：
  - Base added mass: $\mathcal{U}(-2.0, 12.5)\text{ kg}$；Base CoM offset: $\mathcal{U}(-0.1, 0.1)\text{ m}$
  - Link mass: $\mathcal{U}(0.9, 1.1) \times \text{default}$；Link CoM offset: $\mathcal{U}(-0.01, 0.01)\text{ m}$
  - Motor strength: $\mathcal{U}(0.8, 1.2) \times \text{default}$；PD gains: $\mathcal{U}(0.9, 1.1) \times \text{default}$
  - Ground friction: $\mathcal{U}(0.2, 1.25)$；Action delay: $\mathcal{U}(0, 2)$ control steps
  - Push interval: `12 s`；Push velocity: $\mathcal{U}(-0.4, 0.4)\text{ m/s}$
- **深度感測隨機化（Table 10）**：
  - Camera position offset: $\mathcal{U}(-0.01, 0.01)\text{ m}$；Camera orientation offset: $\mathcal{U}(-1, 1)^\circ$
  - Horizontal / Vertical FoV offset: $\mathcal{U}(-1, 1)^\circ$；Self-occluded pixel noise: $\mathcal{N}(0, (0.1\text{ m})^2)$
- **終止條件（Appendix A.7）**：
  1. 達到最大回合時長（`20.0 s` / `1000` 步）
  2. 機器人超出訓練地形邊界
  3. 非足部連桿（除 `left/right_ankle_roll_link` 與 `left/right_ankle_pitch_link` 外所有連桿）接觸力 `> 1.0 N`
  4. 姿態嚴重失穩（`|\text{roll}| > 1.0 rad` 或 `|\text{pitch}| > 1.2 rad`）
  5. Gap 地形中任一足部低於地面基準超過 `0.15 m`

---

### 6. 網路架構、訓練超參數與評測指標（Tables 8, 9 & Sec. 4）

- **網路架構（Table 8）**：
  - `Proprioception Encoder`: `EqMLP[512, 256, 128] -> 128` (ELU)
  - `Depth Encoder`: `EqLiftConv2d(1->32, k=8, s=4, pad=0)` + 2× `EqNonLiftConv2d(32->64 k=4 s=2, 64->128 k=3 s=2)` → `128×1×1` (ELU)
  - `Temporal Encoder`: `EqGRU(hidden=256, layers=1)`；`Fusion Encoder`: `EqMLP[512, 256, 128] -> 48` (ELU)；3 Latent Linear Heads 各 `16` 維（$\hat{z}^f_t, \hat{z}^b_t, \hat{z}^p_t$）
  - `Estimator`: `MLP[512, 256, 128] -> 3` (ELU)
  - `MoE Actor`: 5 Experts (`MLP[1024, 512, 128] -> 21` ELU) + Gate (`MLP[128] -> 5` ELU + Softmax)
  - `Multi-Critic`: 3 獨立 `MLP[512, 256, 128] -> 1` (ELU)
  - `Foothold Imagination Model`: `MLP[256, 128] -> 6` (ELU)
  - `Multi-Discriminator AMP`: 5 獨立 `MLP[512, 256, 128] -> 1` (ReLU)
- **訓練超參數（Table 9）**：
  - 4 獨立 Adam 優化器（初設 `lr = 5e-4`）；`gamma = 0.99`, `gae_lambda = 0.95`, `desired_kl = 0.01`, `min_std = 0.2`, `value_loss_coef = 1.0`, `entropy_coef = 0.005`, `num_envs = 4096`, `num_steps_per_iter = 24`, `num_learning_epochs = 5`, `num_encoder_epochs = 1`, `num_mini_batches = 4`, `~20,000 iterations`。
  - 編碼器與估測器混合損失係數：`H^b MSE = 2.0`, `H^f MSE = 1.0`, `o^p_{t+1} MSE = 5.0`, `VAE KL = 1.0`, `Velocity MSE = 2.0`。
  - AMP 損失超參數：`weight_decay = 1e-4`, `w^gp = 20.0`。
- **評測指標（Sec. 4, Table 2 & Figs. 5–6）**：每類地形 `1,000` 次隨機試次、`20 s`、`1.0 m/s` 前進指令，計算 **Success Rate (SR)**、**Safe Foothold Rate (SFR)**（支撐比 $1 - \rho > 75\%$，即 $\rho < 0.25$）、**Mean Support Ratio (MSR)**（著地足平均支撐比 $\text{mean}(1 - \rho)$）、**Average Power (AP)**、**Peak Foot Contact Force (PFCF)**。

---

## 第二部分：本專案與論文的明確差異（Intentional Deviations）

| 項目 | 論文原設計（[SSR_Paper.pdf](SSR_Paper.pdf)） | 本專案實作（`SSR-mjlab`） | 原因與影響評估 | 可切換性／未來對齊 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 物理模擬後端** | Isaac Gym（PhysX GPU） | **MJLab `1.6.0`**（MuJoCo Warp + `TerrainBroadphase NXN`） | 本專案明確要求以 MJLab 復現；MuJoCo 接觸求解、關節摩擦／阻尼與 Isaac Gym 存在微小引擎差異，但透過相同 50 Hz 週期、Table 14 增益與 Table 10 隨機化維持任務等價性 | 固定架構 |
| **2. 機器人型號與頭部關節** | **29-DoF AgiBot X2**（21 策略關節 + 8 固定關節） | **31-DoF AgiBot X2 Ultra 排除 2 個頭部關節**（`head_yaw/pitch_joint` 連同頭部 `1.719 kg` 慣量與幾何固定合併至 `torso_link`） | 本專案使用 X2 Ultra 資產且明確指定訓練排除雙頭關節；合併後總自由度、21 個策略關節順序、轉軸方向與質心分布與論文高度一致 | 可透過建構器開關調整是否保留頭部慣量 |
| **3. AMP 模組啟用狀態** | 以 71 段（521 s）私藏動捕＋AMASS 資料集啟用 5 地形 AMP（`w_s=0.2`） | **已建置並驗證 70 段獨立公開 AMASS `SMPL-X N`（140 檔 $C_2$ 鏡像、`assets/amp_dataset/`，詳見 [AMP_DATASET.md](AMP_DATASET.md)）與全套 5 地形標準 63 維 AMP 訓練管線（含微屈膝與 `0.98` 軟限位對齊重定向、`AmpObsNormalizer`、`AmpReplayBuffer`、跨卡不變排程 `amp_num_updates=2 / amp_batch_size=4096`、自第 0 輪起即時 `w_s=0.20` 並保留可選 `--amp-style-warmup-iters` 預熱、均衡片段採樣、`amp_guardrails=True` 極簡任務對齊護欄、`AMP/*` 分地形 TensorBoard 診斷與可攜路徑解析）；預設仍維持 `use_amp=False`（`NoStyle`）以保向後相容** | 論文未公開原始私藏動捕；本專案以公開 AMASS 100% 真實光學動捕對齊 Table 11 結構，保持標準 63 維無條件 5 判別器、Table 6 全部 20 項原式與 Table 9 顯式超參數 100% 不動，並保留預設 `NoStyle` 基準線以便對照消融 | CLI `--use-amp true`（自動載入 `assets/amp_dataset`，可搭配 `--amp-guardrails false` 一鍵還原純 Table 6 消融）隨時啟用 |
| **4. 碰撞幾何與自遮擋網格分離** | 未公開碰撞幾何簡化細節；Algorithm 1 對地形與連桿網格進行射線查詢 | **物理碰撞**使用參考 [x2_ultra_no_head.xml](x2_ultra_no_head.xml) 的精調膠囊體（保留官方 `x2_ultra.xml` 全部慣量）；**自遮擋**使用官方 STL 降面網格（`<15k` 三角形；包絡尺寸誤差 `<1 mm`，最大邊界角點誤差 `7.68 mm` 於 `torso_plus_link.STL`，低於 `±10 mm` 相機隨機化與 `36×36` 深度單像素尺度） | 官方 STL 總面數達 204 萬面，直接用於 MuJoCo 碰撞與 4,096 環境射線查詢會造成嚴重效能瓶頸與足底尖角卡階梯問題 | `model.py` 可設定幾何模式 |
| **5. 單卡／多卡執行方式** | 單張 RTX 4090 上運行 4096 envs | **預設單卡訓練**，並原生支援 CLI / `torchrun` 多卡 DDP（4× RTX 6000 Ada Pro 預設 `--num-envs 4096` 自動均分為每卡 1024 envs） | 本機與伺服器硬體分工不同；保持總體 rollout batch `4096 × 24` 不變以確保超參數與論文收斂曲線一致 | 可傳入 `--per-gpu-envs` 擴大總批次 |
| **6. `TARGET_BASE_HEIGHT` 與雙足平均 `z_ref`** | Table 7 標註 $h_b^{\text{tar}} = 0.68\text{ m}$ | 校準為 **`0.64 m`**，非 Gap 地形 $z_{\text{ref}}$ 採雙足正下方平均地形高程 `0.5*(z_R + z_L)` | X2 Ultra 實測完全伸直僅 `0.6752 m`、官方 `HOME_KEYFRAME` 靜平衡為 `0.6611 m`，硬追 `0.68 m` 會逼迫策略鎖直膝墊腳；雙足平均 `z_ref` 亦消除爬梯時骨盆跨越階緣的階躍跳變 | 常數位於 `rewards.py` |
| **7. 條件式 No-AMP 步態引導與 AMP 極簡任務對齊護欄** | Table 6 僅含 20 項（依賴 AMP 提供正向邁步、自然步幅／抬腿高度與上身／下肢姿態先驗），`feet_air_time` 為 `-2.0 * max(t_air - 0.4, 0) * c_first`；Sec. 4.1 (p. 6) 僅於單一 `1.0 m/s` 評測 | **`use_amp=True & amp_guardrails=False` 100% 維持論文 Table 6 原式 20 項與無門控 $r^s$**；<br>**`use_amp=True & amp_guardrails=True`（預設）**：**零手工步態項**（Table 6 全部 20 項 100% 原式不動），僅加入兩項文獻標準、嚴格 $C_2$ 對稱之任務對齊護欄：(1) **乘法式任務–風格門控** $r^s_{\text{eff}} = r^s \cdot (0.25 + 0.75\,p_{\text{move}})$（`is_zero_cmd` 時保持 `1.0`，對齊 *FMP*、*Selective AMP* arXiv:2604.19102、*State-Dependent AMP* arXiv:2605.18611）；(2) **`amp_lin_vel_guard`** $0.30\exp(-\|v_{xy} - v_{xy}^{\text{cmd}}\|_2^2 / 0.08) - 0.60\max\!\big(\frac{0.50 - p_{\text{lin}}}{0.50}, 0\big)\cdot \mathbb{1}(\|v_{xy}^{\text{cmd}}\|_2 > \epsilon)$（正常行走 $p_{\text{lin}} \ge 0.50$ 零停滯懲罰，對齊 `AMP_for_hardware` / `HumanMimic` `[11]`）；<br>**`use_amp=False` 時為精簡 24 項 C2 嚴格對稱引導**（保留 Table 14 PD／`action_scale` 與 Table 6 `contact_slippage = -0.2` 不動）：(1) `feet_air_time` 採全指令防跳寬平頂單支撐獎勵 `0.35 * clip((t_air-0.12)/0.10, 0, 1) * p_move * 1[n_con=1 & moving & 0.12<t_air<0.70 & t_stance<1.20]`，搭配上界騰空密集懲罰 `-2.0 * sum(max(cur_air - 0.70, 0))`、雙足騰空防袋鼠跳懲罰 `-0.80 * 1[n_con=0 & has_contact]` 與短擺動小碎步落地懲罰 `-2.5 * sum(c_first * 1[moving & t_air>0 & has_contact_i] * max(1 - t_air/0.22, 0)^2)`；(2) `feet_lateral_distance` 加入柔順二次防內收 `-25.0 * max(0.22 - d_y, 0)^2`；(3) `no_amp_lin_vel_fine` 採寬容高斯 `0.50 * exp(-err^2/0.08)` 搭配死區反停滯 `-0.60 * max((0.60 - p_lin)/0.60, 0)`；(4) `no_amp_joint_posture` 整合腰臂姿態（`waist_yaw=2.0`, `shoulder_pitch=0.4`, 其餘臂 `0.8`）與柔和髖偏航／滾轉約束（`hip_yaw=1.2/(1+2*cmd_wz^2)`, `hip_roll=0.3`）；(5) `no_amp_upper_body_vel`（`waist_yaw=0.04`, 臂 `0.005`）；(6) `no_amp_foot_clearance` 採無狀態單側水平足速加權三點最低淨空（`h_sole_min = min(腳跟, 中心, 腳尖)` 門檻 `5.0 cm`、`w=0.25`、`v_cap=2.0 m/s`，精準透過踝背屈消除中擺拖腳尖、零高抬腿誘因且不干擾樓梯高台） | 實證顯示：(a) 在 `use_amp=True` 純 Table 6（`amp_amass_v2`）下，平地直腿與肩部限位已歸零，但低速 `0.3–0.5 m/s` 面對 `15–20 cm` 樓梯時，寬高斯 $\sigma_v=0.25$ 搭配無門控加法 $r^s$ 會誘發「階前安全站停套利」（`STAIRS_UP L12` 停滯率 `67–92%`、`stairs_up` 課程卡於 L12–14），故引入零手工步態干預之乘法風格門控與死區防停滯切斷套利；(b) 在 `use_amp=False` 下，24 項引導同時解決雙足同相袋鼠跳、貼地滑行、低速下樓併步與中擺拖腳尖小碎步 | 由 `use_amp` 與 `--amp-guardrails` 控制；傳入 `--use-amp true --amp-guardrails false` 即 100% 還原純 Table 6 |

---

## 第三部分：論文未明確定義之參數選擇與依據（Unspecified Parameters）

以下為經逐頁查核 [SSR_Paper.pdf](SSR_Paper.pdf) 後確認未明確寫出數值、並由本專案結合實機規格／參考文獻／物理與幾何約束所選定之參數：

| 編號 | 參數項目 | 論文原文狀況 | 本專案選定值 | 選擇依據 |
| :-: | :--- | :--- | :--- | :--- |
| **U1** | 物理步長 `physics_dt` 與 `decimation` | 僅指定策略輸出 **50 Hz**，未給子步長 | `physics_dt = 0.005 s`、`decimation = 4`（200 Hz 物理 / 50 Hz 控制） | Isaac Gym `legged_gym` 人形機械人與 `RPL-mjlab` 之標準 50 Hz 物理降採樣比，在接觸穩定性與 4,096 環境模擬速度間取得最佳平衡 |
| **U2** | 腰部 D435i 相機父連桿與掛載偏置 | 附錄 D 僅載明「腰部前向 D435i、俯角 50°」，未給連桿名稱與 XYZ 偏置 | 掛載於 **`waist_yaw_link` 上前緣**（約 `pos=[0.12, 0.0, 0.095]`，俯角 `50°` 繞 `+Y`） | 依實機照 [robot_camera_mount.png](robot_camera_mount.png) 確認相機固定於 `waist_yaw` 前伸支架（隨腰偏航轉動、不受 `waist_pitch/roll` 影響），符合左右鏡像對稱性 |
| **U3** | 深度圖等效 FoV、裁切邊界 `[d_min, d_max]` 與正規化 | 附錄 D 描述 D435i（`87°×58°`）由 `640×360` 降採樣並「cropped to `36×36`」；Algorithm 1 僅符號化記為 $(d_{\min}, d_{\max})$ | **等效 `HFoV ≈ 56.3° (±1°)`、`VFoV = 58° (±1°)`**、`d ∈ [0.1, 3.0] m` 線性正規化至 **`[0, 1]`** | 還原實機「先將 `640×360` 等比縮放至 `64×36` 再中心裁切為 `36×36`」的真實投影幾何（無水平畸變）；`0.1–3.0 m` 覆蓋腳下至前方 3 公尺所有障礙並避免零距離深度空洞 |
| **U4** | 本體感覺歷史長度 $h$ | Sec. 3.1/Table 13 記為 $o^p_{t-h+1:t} \in \mathbb{R}^{72\times h}$，未給 $h$ | **`h = 5`**（對應 `0.1 s` 歷史視窗，重組維度 `84×5 = 420`） | 1. 420 維輸入與 Table 8 Proprioception Encoder 首層 `512` 維最自然匹配；2. 與 AMP 採用的 5 幀時間視窗完全對齊；3. 長期記憶主要由後端 `EqGRU(256)` 承擔 |
| **U5** | 底座高度圖 $H^b_t$ (`18×10`) 範圍與間距 | Table 8/12 指定維度 `18×10 = 180` 且須滿足 $M_{2D}$ 翻轉對稱，未給間距 | 間距 **`0.10 m`**；$x \in [-0.50, 1.20]\text{ m}$（18 點），$y \in [-0.45, 0.45]\text{ m}$（10 點） | $y$ 軸 10 點嚴格對稱於 `0` 以滿足 $M_{2D}$；$x$ 軸覆蓋足後方至前方 `1.2 m`，可完整看見最難 `0.80 m` 溝壑與下一落腳階梯 |
| **U6** | 預設站姿關節角 $\theta^{\text{def}}$ | Table 7 僅指定目標底座高度 $h^{\text{tar}}_b = 0.68\text{ m}$ | 嚴格採用 [x2_constants.py](x2_constants.py) 的 `HOME_KEYFRAME` | `pelvis z=0.68 m`，`(-0.1 + 0.3 - 0.2 = 0)` 使足底自然平貼地面且雙膝微彎遠離奇異點，雙臂左右嚴格鏡像對稱 |
| **U7** | Foothold $\varepsilon_h$、離散高斯採樣網格、足底中心與啟動前 $r^f$ 行為 | Eqs. 1–3 明示 `22.5×10 cm` / `2.5 cm`（`10×5` 點）與等級 `> 2` 啟動，未明示 $\varepsilon_h$ 與高斯採樣網格數 | 1. $\varepsilon_h = 0.03\text{ m}$<br>2. **`5×5` 確定性離散高斯加權網格**（$\hat{\mu}\pm 2\hat{\sigma}$，$\hat{\sigma}\in[0.01, 0.30]\text{ m}$），並以 **step $t$ 物理步進前**底座位姿將 $\hat{\mu}_t$ 投影至世界座標（對齊 `RolloutStorage` 監督基準幀）<br>3. 足底中心 `x_offset = +0.038 m`<br>4. 監督擺動與離地幀（`((~c_t) | (~c_{t+1})) & has_future`，排除靜止支撐幀 `c_t=1 & c_{t+1}=1`）並於訓練批次加入 $C_2$ 鏡像擴增<br>5. 等級 `≤ 2` 時想像模型與 `critic_foothold` 照常預熱，但策略優勢權重 **`w_f = 0.0`**，達等級 `> 2` 後永久開啟 `w_f = 0.25`，並於 TensorBoard 同步記錄各非斜坡地形 `Foothold/SFR_*`、`Foothold/MSR_*` 與 `Foothold/imagined_sigma_mean` | `0.03 m` 低於最小台階高度 `0.05 m` 能準確區分支撐與懸空；`5×5` 確定性高斯網格無蒙地卡羅變異數且可於 GPU O(1) 向量化；step $t$ 基準幀消除 `1 m/s` 時約 `2 cm` 前推偏移；`+0.038 m` 吻合 `ankle_roll_link` 足底 7 膠囊幾何中心；納入離地幀（`c_t=1 -> c_{t+1}=0`）對齊 `rewards.py` 之 `1 - c_{t+1}` 門控避免 OOD，同時排除靜止支撐幀杜絕 $\hat{\sigma}$ 坍縮至下界 `0.01 m`；啟動前設 `w_f = 0` 可避免平坦地面常數 `r^f = 1` 經優勢標準化放大干擾早期步態 |
| **U8** | 編碼器三組訓練用解碼器架構與 VAE ELBO 歸約 | Table 8/9 僅給定重建目標與損失權重，未列出解碼器 MLP 寬度與歸約方式 | 完整 72 維 $\hat{o}^p_{t+1}$ 與 $100$ 維 $\hat{H}^f_t$ 採 **`MLP[64, 128]`**；$180$ 維 $\hat{H}^b_t$ 採 **`MLP[128, 256]`**（皆為 ELU）；KL 總和除以 `72` 以對齊 `F.mse_loss` 平均歸約；高度圖目標採 `legged_gym` 標準 `clip(-1, 1) * 5.0`（`OBS_HEIGHT_CLIP = 1.0`, `OBS_SCALE_HEIGHT = 5.0`）與 `num_encoder_epochs = 1` | 嚴格對應論文 Sec. 3.1 引用的文獻 **DreamWaQ `[40]`**（遞增對稱 VAE 解碼器 `MLP[64, 128]` ELU、重建完整 $\hat{o}^p_{t+1} \in \mathbb{R}^{72}$）；高度圖先裁切至 `[-1, 1] m` 再 `5.0×` 縮放使地形重建項與 `o^p_{t+1}` 損失梯度平衡並防範離群尖峰 |
| **U9** | Appendix A.7 終止閾值、接觸閾值、軟限位係數與 Rudin `[53]` 課程門檻 | 附錄 A.7 僅定性列出 5 項終止條件；A.1 引用 Rudin `[53]` | 非足部連桿（除 `ankle_pitch/roll`）終止接觸力 `> 1.0 N`；足部著地判定採 MJLab `ContactSensor` `[B, N, H, 3]` 4 物理子步峰值 **`> 1.0 N`**；`single_support` 嚴格依 Table 6 實作 0.2 s 滑動視窗內 `n_con == 1` 或零指令；軟限位係數 **`0.98`**；`|roll|>1.0` 或 `|pitch|>1.2 rad`；Gap 足部墜落 `z_foot < z_ground - 0.15 m`；課程依 `spawn_dir` 計算有號位移（`> 4.0 m` 升級、`< 0.5×expected` 降級），`slope` 中途重採樣鎖定同向 | 足部 `1.0 N` 門檻符合 Isaac Gym / MJLab 標準並消除腳底擦地誤判騰空；`spawn_dir` 與 `slope` 中途鎖向防止 10 s 重採樣反號折返造成錯誤降級；`0.98` 軟限位確保預設站姿零越界 |
| **U10** | PPO 優化細節、本體觀測縮放／裁切與網路初始化 | 論文指明 4 獨立 Adam 優化器與單次編碼，未單獨列出 `clip_param` / `max_grad_norm` / clipped value loss / obs & action clip | 本體感覺縮放 `omega*0.25, cmd*[2,2,0.25], q-q_def, dq*0.05`；高度圖採 `legged_gym` 標準 `clip(-1, 1) * 5.0`（`OBS_HEIGHT_CLIP = 1.0`, `OBS_SCALE_HEIGHT = 5.0`）；統一以 `clipped_actions`（`ACTION_CLIP = 10.0`）回授並對觀測施加奇函數裁切 `OBS_CLIP = 20.0`；`MoEActor` 輸出層正交初始化 `gain=0.01`；`opt_ppo` 採單一 PPO Adam、鏡像批次嚴格依 `rsl_rl` `[8]` 使用真實採樣密度 `old_log_probs.repeat(2)`（純資料擴增 `symmetry_loss_coef = 0.0`）、標準 `rsl_rl` **每 mini-batch** 對稱 Adaptive KL（`lr ∈ [1e-5, 1e-2]`、`use_clipped_value_loss=True`、Actor/Critic 各自 `clip_grad_norm_(1.0)`）；更新 PPO 時對 $(\hat{z}_t, \hat{v}_t)$ 執行 `.detach()`；`clip_param = 0.2` | `ACTION_CLIP = 10.0` 涵蓋全關節行程同時壓低二次項獎勵爆炸百倍；因反射 Jacobian $|\det J_{M_a}|=1$，鏡像動作之真實採樣分母即為 `old_log_probs`（自帶對稱收斂保護）；標準 `rsl_rl` 每 mini-batch Adaptive KL 提供 epoch 內即時 KL 煞車保護 |
| **U11** | Multi-Discriminator AMP 訓練排程、回放緩衝與 $w_s$ 預熱（Sec. 3.4 p. 6, Table 6 p. 15, Table 9 p. 16） | 論文給定 $w_s = 0.2$、`lr = 5e-4`、`weight_decay = 1e-4`、`w^{gp} = 20.0` 與 5 幀 315 維輸入，但未明示每輪判別器步數、批次大小、策略回放緩衝區、輸入標準化及早期風格權重排程 | `amp_num_updates = 2`（跨卡不變）、全域 `amp_batch_size = 4096`、`amp_replay_buffer_size = 500_000`、`AmpObsNormalizer`（DDP 同步）、`amp_balanced_sampling = True`、以及預設 `amp_style_warmup_iters = 0`（自第 0 輪即啟用論文 Table 6 之 `w_s = 0.20`，記錄為 `AMP/w_style`；仍保留 `--amp-style-warmup-iters` 與 `--amp-style-warmup-init-weight` 供選用線性預熱） | 20k 實測對比（`v1` vs `v2`）顯示：(1) `amp_num_updates = 2` 單獨即可將 `Loss/kl_mean` 由 `0.0347` 壓低 `2.5×` 至 `0.0140` 並消除判別器過度分離；(2) 在無手工擺腿獎勵下，長達 `3,000` 輪的 `w_s` 預熱（`0.05 → 0.20`）反而削弱早期邁步探索先驗，使前 2.5k 輪課程起跳落後約 `1,500` 輪並壓縮高學習率視窗；因此預設設 `amp_style_warmup_iters = 0` 立即啟用 `w_s = 0.20`，同時保留 `amp_num_updates = 2` 與全部 Table 9 顯式超參數不動 |
