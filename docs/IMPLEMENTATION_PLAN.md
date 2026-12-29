# SSR (CoRL 2026) MJLab 完整復現實作計畫

本計畫定義於 `SSR-mjlab` 內，使用 **MJLab (`1.6.0`)** 嚴格復現論文 [SSR_Paper.pdf](SSR_Paper.pdf)（*SSR: Scaling Surefooted and Symmetric Humanoid Traversal Toward the Open World*, CoRL 2026），並參考 `RPL-mjlab` 的 MJLab 工程架構（固定連桿慣量合併、Warp 自遮擋深度渲染、`TerrainBroadphase`、`torchrun` DDP）。

> **同步參考文件**：本實作計畫之完整 RL 任務規格表、論文對照差異與未明示參數選定依據，已整理於 [RL_TASK_SETUP_AND_DEVIATIONS.md](RL_TASK_SETUP_AND_DEVIATIONS.md)。

---

## 1. 目標與總體架構（Goal & Architecture Overview）

### 1.1 核心規格與邊界
- **機器人平台**：AgiBot **X2 Ultra**（專案內建官方資產：[x2_ultra](../assets/robots/x2_ultra)）。
  - 基於官方 [x2_ultra.xml](../assets/robots/x2_ultra/x2_ultra.xml) 建構（保留全部官方質量、質心、慣量、關節與力矩限位，並由 [x2_ultra_simple_collision.urdf](../assets/robots/x2_ultra/x2_ultra_simple_collision.urdf) 補齊關節速度限位）。
  - **訓練中排除 2 個頭部關節**（`head_yaw_joint`、`head_pitch_joint`），將頭部連桿質量（合計 `1.7193 kg`）與幾何固定合併至 `torso_link`；同時焊接 `waist_pitch_joint`、`waist_roll_joint` 與左右手腕 6 軸至父連桿，形成與論文完全一致的 **21 DoF** 策略控制模型。
  - 物理碰撞幾何參考 [x2_ultra_no_head.xml](x2_ultra_no_head.xml) 的精調膠囊體（含足底 7 根平行膠囊 `r=0.015 m`）；Warp 自遮擋深度渲染使用官方真實連桿 STL 的 `<1 mm` 降面網格（全身 `< 15,000` 三角形）。
  - 預設站姿 $\theta^{\text{def}}$ 採用 [x2_constants.py](x2_constants.py) 中的 `HOME_KEYFRAME`；PD 增益與動作縮放嚴格採用論文 **Table 14**。
- **AMP 模組政策**：完整實作論文第 3.4 節之**地形專屬多鑑別器 AMP（5 個地形鑑別器、5 幀 63 維特徵、LSGAN + 梯度懲罰 $w^{\text{gp}}=20.0$、權重衰減 `1e-4`、`AmpObsNormalizer`、`AmpReplayBuffer`、`MotionClipDataset` 均衡採樣）**，並已以公開 AMASS `SMPL-X N` 建置完成 70 段（140 檔 $C_2$ 鏡像）5 地形資料集 [assets/amp_dataset/](../assets/amp_dataset/)（詳見 [AMP_DATASET.md](AMP_DATASET.md)）。預設配置仍維持 **`use_amp: bool = False`**（$r^s \equiv 0$、$w_s = 0.0$、略過鑑別器更新）以保留 `NoStyle` 基準與向後相容，透過 `--use-amp true` 即可啟用完整 5 地形 AMP 訓練。
- **硬體與分散式訓練**：
  - 本機（NVIDIA RTX 4090 Laptop 16 GiB）負責程式碼開發、單元測試、深度影像目視檢查與小規模訓練煙霧測試。
  - 完整訓練於 **4× NVIDIA RTX 6000 Ada Pro（4× 48 GiB）** 執行。
  - CLI 預設為**單卡訓練**（`python scripts/train.py`），透過 `torchrun --standalone --nproc-per-node=4` 啟用多卡 DDP；預設 `--num-envs 4096` 自動均分至各卡（4 卡各 1024 envs，嚴格保持論文 `4096 × 24 = 98,304` 的總批次大小），亦提供 `--per-gpu-envs` 覆寫。
- **程式碼與專案語言規範**：實作階段（包含所有 Python 程式碼、docstring、註解、CLI 訊息、日誌鍵值、`README.md` 與 Conventional Commits 訊息）一律以 **英文（English）** 為主。

### 1.2 系統架構流程圖

```mermaid
flowchart TD
    subgraph Sim["MJLab 平行模擬環境 (SsrEnv, 50 Hz, dt=0.005x4)"]
        X2["AgiBot X2 Ultra 21-DoF\n(去頭關節 + 合併慣量 + 膠囊碰撞)"]
        Terr["5 種地形 x 20 等級 (8m x 4m)\nTerrainBroadphase NXN + 2.5cm 高度柵格"]
        Cam["Warp 自遮擋深度相機 (Algorithm 1)\nwaist_yaw 俯角 50° / 等效裁切 36x36"]
        Cmd["兩階段指令採樣 (Tables 4 & 5)\nRudin 課程升降級與全域等級同步"]
    end

    subgraph Perc["C2 等變感知模組 (Equivariant Perception)"]
        Proprio["T(o^p_{t-4:t}) ∈ R^{84x5}\nEqMLP[512,256,128] -> 128"]
        Vision["I_t ∈ R^{1x36x36}\nEqCNN[32,64,128] k=[8,4,3] s=[4,2,2] pad=0 -> 128"]
        Fusion["對稱拼接 [u_L, v_L, u_R, v_R]\nEqGRU(256) -> Fusion EqMLP[512,256,128]"]
        Z["Latent ẑ_t ∈ R^{48}\n[ẑ^f(16), ẑ^b(16), ẑ^p(16)] (訓練期接 KL + 3 解碼器)"]
        Est["Velocity Estimator\nMLP[512,256,128] -> v̂_t ∈ R^3"]
    end

    subgraph Ctrl["決策、想像、對稱擴增與評論模組"]
        Actor["MoE Actor (5 Experts [1024,512,128] + Gate 128)\no^a_t = [o^p_t, v̂_t, ẑ_t] ∈ R^{123} -> a_t ∈ R^{21}"]
        Critics["Multi-Critic (3x MLP[512,256,128])\nV_l (w_l=1.0), V_f (w_f=0.25), V_s (use_amp? 0.2 : 0.0)"]
        FI["Foothold Imagination Model\nMLP[256,128](s_t, a_t) -> (μ̂_1,σ̂_1,μ̂_2,σ̂_2)\nglobal_mean_level > 2 永久啟動擺動想像 r^f_t"]
        Sym["Latent-Space Symmetry Augmentation\n對稱軌跡 τ ∪ τ^g (不須重跑模擬與編碼器)"]
        AMP["Terrain Multi-Discriminator AMP\n5x MLP[512,256,128] ReLU (預設 use_amp=False)"]
    end

    Sim --> Proprio
    Sim --> Vision
    Sim --> Est
    Proprio --> Fusion
    Vision --> Fusion
    Fusion --> Z
    Sim --> Critics
    Sim --> FI
    Sim -. "use_amp=True 時啟用" .-> AMP
    Z --> Actor
    Est --> Actor
    Z --> Sym
    Est --> Sym
    Sym --> Actor
    Sym --> Critics
```

---

## 2. 專案目錄結構（Project Layout）

所有開發位於 `SSR-mjlab`（不改動現有 `docs/SSR_Paper.pdf`、`docs/robot_camera_mount.png`、`docs/x2_ultra_no_head.xml`、`docs/x2_constants.py`）：

```text
SSR-mjlab/
├── pyproject.toml                       # uv_build，鎖定 mjlab==1.6.0 (對齊 RPL-mjlab)
├── mjlab-env.sh                         # 環境設定腳本 (CUDA / Warp / uv)
├── README.md                            # 安裝、開發測試與 4× RTX 6000 Ada 訓練手冊
├── docs/
│   ├── SSR_Paper.pdf                    # 原始論文（唯讀）
│   ├── robot_camera_mount.png           # 實機腰部 D435i 安裝位置參考圖（唯讀）
│   ├── x2_ultra_no_head.xml             # 膠囊碰撞幾何與足底 7 膠囊參考檔（唯讀）
│   ├── x2_constants.py                  # HOME_KEYFRAME 預設站姿參考檔（唯讀）
│   ├── IMPLEMENTATION_PLAN.md           # 本實作計畫書
│   └── RL_TASK_SETUP_AND_DEVIATIONS.md  # RL Task Setup 總表與論文差異／參數依據文件
├── scripts/
│   ├── prepare_x2_assets.py             # 由官方 STL 生成 <15k 面降面網格 + 相機視角視覺檢查
│   ├── train.py                         # 預設單卡；支援 torchrun 多卡 DDP、TensorBoard / --wandb
│   ├── eval.py                          # 論文 Table 2 / Figs. 5–6 評測指標 (SR, SFR, MSR, AP, PFCF)
│   ├── play.py                          # 策略視覺化回放與錄影
│   └── export_onnx.py                   # 匯出部署用 ONNX（Equivariant Encoder + Estimator + MoE Actor）
├── src/ssr_mjlab/
│   ├── __init__.py
│   ├── robots/
│   │   └── x2_ultra/
│   │       ├── config.py                # 21-DoF 規範順序、Table 14 PD/scale、限位、HOME_KEYFRAME、相機外參
│   │       ├── model.py                 # MjSpec 建構器：官方慣量保留 + 固定連桿合併 + 膠囊碰撞體替換
│   │       ├── joint_control.py         # ActionTerm：動作延遲 U(0,2) + 物理步 PD 力矩 + 增益/強度 DR
│   │       └── meshes_decimated/        # 自動生成之低面數自遮擋 STL (<15k tris total)
│   ├── terrains/
│   │   ├── config.py                    # 5 地形 × 20 等級參數表 (Table 3, 8m × 4m)
│   │   ├── generators.py                # Slope, Stairs, Discrete, Gap, Platform 幾何與碰撞網格生成
│   │   ├── heights.py                   # 2.5 cm GPU 向量化高度柵格 (H^b_t 18×10, H^f_t 2×10×5, ρ(p))
│   │   └── broadphase.py                # 參考 RPL-mjlab TerrainBroadphase (NXN 避免 4096 envs 溢出)
│   ├── sensors/
│   │   ├── warp_kernels.py              # Warp GPU Algorithm 1 射線投射核心（地形 + 自遮擋 + 遮罩輸出）
│   │   └── depth_camera.py              # waist_yaw 相機包裝、640×360->36×36 等效 FoV、Table 10 DR
│   ├── tasks/
│   │   ├── env_cfg.py                   # SsrEnvCfg (train / eval / dev_smoke 預設)
│   │   ├── environment.py               # SsrEnv(ManagerBasedRlEnv)：整合深度圖、高度圖、AMP history、課程
│   │   ├── commands.py                  # 兩階段指令採樣 (Table 4 課程直行 + Table 5 全向追蹤)
│   │   ├── observations.py              # o^p_t(72), o^p_{t-4:t}(5×72), I_t(36×36), s_t(375), s^amp_t(63)
│   │   ├── rewards.py                   # 全部 20 項運動獎勵 (Tables 6–7) + r^f_t (Eq. 2–3) + r^s_t hook
│   │   ├── terminations.py              # Appendix A.7 五項終止條件 (時間/出界/非足部接觸/姿態/溝壑墜落)
│   │   ├── randomization.py             # Table 10 全部 15 項動力學與感測器域隨機化
│   │   └── curriculum.py                # Rudin [53] 20 級課程升降級、全向解鎖與跨卡全域平均等級同步
│   ├── models/
│   │   ├── symmetry.py                  # C_2 對合算子 (T, M_c, M_p, M_v, M_o, M_s, M_a, M_2D, ⊕ 拼接)
│   │   ├── equivariant_layers.py        # EqLinear, EqMLP, EqGRU, EqLiftConv2d, EqNonLiftConv2d
│   │   ├── encoder.py                   # EquivariantEncoder (3 heads + KL + 3 decoders) & VelocityEstimator
│   │   ├── moe_actor.py                 # 5-Expert MoE Actor + Gate + 可學習 std (min_std=0.2)
│   │   ├── multi_critic.py              # 3 個獨立 MLP[512,256,128] Critics (V_l, V_f, V_s)
│   │   ├── foothold.py                  # FootholdImaginationModel [256,128] + Eq.1 NLL + 5×5 高斯網格 ρ̃
│   │   └── amp.py                       # 5 地形 Multi-Discriminator AMP (LSGAN + GP + MotionClipDataset)
│   └── learning/
│       ├── config.py                    # Table 9 超參數、4 獨立 Adam 優化器與預設 use_amp=False
│       ├── storage.py                   # RolloutStorage + 反向掃描未來首次接觸標籤 p*_{i,t}
│       ├── ppo_ssr.py                   # SsrPPO：Latent 對稱擴增、多 Critic GAE、4 優化器、自適應 KL LR
│       ├── trainer.py                   # 單階段訓練迴圈、Foothold 啟動門檻 (mean_lvl>2)、存檔/續訓
│       └── distributed.py               # torchrun DDP 初始化、梯度平均、全域地形等級與 KL all_reduce
└── tests/
    ├── test_x2_robot.py
    ├── test_terrains_and_heights.py
    ├── test_warp_depth.py
    ├── test_rewards_and_foothold.py
    ├── test_symmetry_equivariance.py
    ├── test_amp_module.py
    ├── test_env_and_trainer_smoke.py
    └── test_metrics_eval.py
```

---

## 3. 分階段實作細節（Phase 0 → Phase 5）

### Phase 0：專案初始化與環境建置
1. 建立 `pyproject.toml`（參考 `RPL-mjlab/pyproject.toml`）：
   - `build-system`: `uv_build>=0.13.7,<0.14`
   - 依賴：`mjlab==1.6.0`（git rev `d872bfd2b048da657345c07669172fa284b38abf`）、`warp-lang`、`trimesh`、`scipy`、`tensorboard`、`onnx`、`onnxruntime`、`pytest`，以及可選 `wandb`、`matplotlib`。
   - 提供 `cu126` / `cu130` / `cpu` extras 並設定 `mjlab-env.sh`，確保本機（RTX 4090 Laptop）與伺服器（4× RTX 6000 Ada Pro）均可透過 `uv sync` 一致建置。
2. 建立 `src/ssr_mjlab/` 套件架構與設定入口，驗證 `uv run pytest` 可正常執行。

---

### Phase 1：AgiBot X2 Ultra 機器人資產與控制器

1. **規範 21-DoF 關節順序（Appendix B.1）**：
   - 官方 [x2_ultra.xml](../assets/robots/x2_ultra/x2_ultra.xml) 的關節宣告順序為「左腿 → 右腿 → 腰 → 頭 → 左臂 → 右臂」。
   - 本專案以 `CANONICAL_JOINT_NAMES` 顯式映射到 SSR Appendix B.1 的規範順序「**右腿(6) → 左腿(6) → 腰偏航(1) → 右臂(4) → 左臂(4)**」：
     - `right_leg`: `right_{hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll}_joint`
     - `left_leg`: `left_{hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll}_joint`
     - `waist`: `waist_yaw_joint`
     - `right_arm`: `right_{shoulder_pitch, shoulder_roll, shoulder_yaw, elbow}_joint`
     - `left_arm`: `left_{shoulder_pitch, shoulder_roll, shoulder_yaw, elbow}_joint`
   - 經逐一比對官方 [x2_ultra.xml](../assets/robots/x2_ultra/x2_ultra.xml) 各 `<joint axis=...>`，上述全部 21 軸的實體旋轉正方向與論文 $s_{\text{leg}} = [1,-1,-1,1,1,-1]$、$s_{\text{arm}} = [1,-1,-1,1]$、$-x^{\text{waist}}$ **100% 吻合**。
2. **從官方 XML 建構並合併固定連桿（`model.py`，參考 `RPL-mjlab/model.py`）**：
   - 以官方 [x2_ultra.xml](../assets/robots/x2_ultra/x2_ultra.xml) 為唯一物理慣量與限位真值（完整保留 `pelvis` 質量 `3.523487 kg` 與全部 31 連桿原始慣量張量），並由 [x2_ultra_simple_collision.urdf](../assets/robots/x2_ultra/x2_ultra_simple_collision.urdf) 導入精確關節最大速度 $\dot{\theta}^{\max}$。
   - 程式化將物理碰撞體（`class="collision"`）替換為參考 [x2_ultra_no_head.xml](x2_ultra_no_head.xml) 的精調膠囊體／球體／圓柱組合：含骨盆球 `r=0.075`、大腿/小腿雙膠囊、軀幹膠囊、手臂膠囊與**足底 7 根平行膠囊體 (`r=0.015 m`)**，並加入 `left_foot`/`right_foot` site 及 4 組 `<contact><exclude>` 排除相鄰誤碰撞。
   - **排除頭部 2 關節與鎖定 8 非策略關節**：於 `MjSpec` 階段將 `head_yaw_link`（`0.7200 kg`）與 `head_pitch_link`（`0.9993 kg`）透過平行軸定理將質量、質心與慣量張量固定合併進 `torso_link`（連同 `waist_pitch_link` `0.3924 kg` 與 `waist_roll` 合併至 `torso_link`）；將 `{left,right}_wrist_{yaw,pitch,roll}_link` 固定合併至對應 `{left,right}_elbow_link`。合併前後整機總質量與重心誤差嚴格 $< 10^{-4}\text{ kg}$。
3. **相機安裝 site 與降面自遮擋網格（`scripts/prepare_x2_assets.py`）**：
   - 於 `waist_yaw_link` 上前緣新增深度相機掛載 site `waist_depth_camera`（預設局部偏置約 `pos=[0.12, 0.0, 0.095]`，俯角 `50°`，對齊 [robot_camera_mount.png](robot_camera_mount.png) 實機支架，可於 `config.py` 微調並隨 `waist_yaw_joint` 同步轉動）。
   - 使用 `trimesh` 對參與自遮擋的官方連桿 `.STL`（骨盆、腿部、足部、軀幹、腰、手臂、手腕/手掌）進行保形二次誤差簡化（誤差 `< 1 mm`，全身合計 `< 15,000` 三角形），輸出至 `robots/x2_ultra/meshes_decimated/` 供 Warp Algorithm 1 使用。
   - 撰寫視覺檢查腳本輸出「側視＋斜視」帶深度相機視錐線框之渲染圖，人工核對與 [robot_camera_mount.png](robot_camera_mount.png) 幾何位置一致。
4. **預設站姿、PD 增益與 ActionTerm（`config.py`, `joint_control.py`）**：
   - 預設站姿 $\theta^{\text{def}}$ 與初始位置嚴格採用 [x2_constants.py](x2_constants.py) 的 `HOME_KEYFRAME`：`pos=(0, 0, 0.68)`、`hip_pitch=-0.1`、`knee=+0.3`、`ankle_pitch=-0.2`、`shoulder_pitch=+0.35`、`left/right_shoulder_roll=+0.1/-0.1`、`elbow=-0.87`，其餘 `0.0`。
   - 物理步長 `dt = 0.005 s`、控制降採樣 `decimation = 4`（策略頻率 `50 Hz`, `step_dt = 0.02 s`）。
   - PD 增益與動作縮放嚴格採用論文 **Table 14**：
     - `hip_pitch` / `knee`: $K_p=120, K_d=4, s_a=0.25$
     - `hip_yaw` / `hip_roll`: $K_p=100, K_d=2, s_a=0.25$
     - `ankle_pitch`: $K_p=40, K_d=2.0, s_a=0.25$；`ankle_roll`: $K_p=20, K_d=1.0, s_a=0.25$
     - `waist_yaw`: $K_p=100, K_d=3, s_a=0.2$
     - `shoulder_{pitch,roll,yaw}`, `elbow`: $K_p=30, K_d=1, s_a=0.2$
   - `SsrJointControl(ActionTerm)`（參考 `RPL-mjlab/joint_control.py`）：每個控制步記錄動作並依該環境隨機延遲步數 $d_e \in \{0, 1, 2\}$ 取值，於各物理子步計算：
     $$\tau = \text{clip}\Big(\alpha_{\text{str}} \cdot \big[K_p^{\text{dr}} (\theta^{\text{def}} + s_a \odot a_{\text{delayed}} - \theta) - K_d^{\text{dr}} \dot{\theta}\big],\ -\tau^{\max},\ \tau^{\max}\Big)$$

---

### Phase 2：5 地形 × 20 等級課程、高度柵格與 Warp 深度渲染

1. **5 種地形 × 20 等級網格生成器（`terrains/config.py`, `generators.py`）**：
   - 嚴格對應論文 **Table 3 & Fig. 10**：每個地塊尺寸固定為 **`8.0 m × 4.0 m`**（沿世界 `+x` 軸前進，`y ∈ [-2.0, 2.0]`），前後預留平坦起始/結束緩衝區，配置為 `20 rows (level 0..19) × N cols`（包含全部 5 類地形等比例分布）：
     1. **Slope（斜坡）**：傾角 $[0, 20]^\circ$（含上坡與下坡，中繼平臺銜接；標記 `is_slope=True` 供 Foothold Eq. 2–3 豁免）。
     2. **Stairs（樓梯）**：上樓＋下樓交替，踏步長度 $L \in [0.25, 0.40]\text{ m}$、踏步高度 $H \in [0.05, 0.20]\text{ m}$。
     3. **Discrete（離散方塊）**：隨機凸起/凹陷與踏步障礙，$H \in [0.05, 0.20]\text{ m}$。
     4. **Gap（溝壑）**：沿 `+x` 分布溝壑，寬度 $W \in [0.10, 0.80]\text{ m}$、深度 $D \in [0.30, 0.60]\text{ m}$；記錄各地塊溝壑 $x$ 區間供 Gap 墜落終止條件精確檢查。
     5. **Platform（高台）**：連續階躍高台，高度 $H \in [0.05, 0.40]\text{ m}$。
2. **向量化 `2.5 cm` 高度柵格與 `TerrainBroadphase`（`heights.py`, `broadphase.py`）**：
   - 建立全地圖 **`2.5 cm`（`0.025 m`）解析度 2D 高度柵格**，精確匹配足底支撐區域採樣間距 `2.5 cm`，實作純 GPU O(1) 查詢以同時供給 $H^b_t$（`18×10`, `0.10 m` 間距, $x \in [-0.50, 1.20]\text{ m}, y \in [-0.45, 0.45]\text{ m}$）、$H^f_t$（`2×10×5`, `22.5×10 cm`, `2.5 cm` 間距）與支撐缺損 $\rho(p)$。
   - 參考 `RPL-mjlab/broadphase.py` 實作 **`TerrainBroadphase (NXN)`**，透過靜態地形 AABB BVH 與靜動分離檢索消除 4,096 環境下 MuJoCo Warp sweep-and-prune 碰撞對溢位。
3. **Warp 自遮擋深度相機（`sensors/warp_kernels.py`, `depth_camera.py`）**：
   - 參考 `RPL-mjlab/warp_kernels.py` 嚴格實作論文 **Algorithm 1**：
     - 保持靜態地形網格與各連桿降面網格於各自局部座標系建構 BVH，每步僅將各環境相機射線反向變換至地形與各連桿局部座標系，不重編動態 BVH。
     - 先以每連桿包圍球距離快速剔除無交集連桿；若 $t_{\text{occ}} \le d_{\min}$ 提前結束迴圈（Algorithm 1 Line 12）。
     - 同步輸出 **`is_self_occluded` 布林張量**（當最近命中來自機器人連桿而非地形時為 `True`），供後處理對自遮擋像素施加論文 Table 10 規定的 $\mathcal{N}(0, (0.1\text{ m})^2)$ 高斯雜訊。
   - **等效裁切 FoV 與正規化**：模擬 D435i `640×360`（`87°×58°`）等比縮放至 `64×36` 後中心裁切為 `36×36` 的透視幾何，即設定 `HFoV = 56.3° ± 1°`、`VFoV = 58° ± 1°`（皆為設定檔可調參數），並加上相機位置 `U(-0.01, 0.01) m` 與姿態 `U(-1, 1)°` DR；計算垂直 z-深度 $c = (1 + t_x^2 + t_y^2)^{-1/2}$ 後裁切至 $[0.1, 3.0]\text{ m}$ 並正規化至 $[0, 1]$。

---

### Phase 3：SSR MJLab 環境（`SsrEnv`）

1. **觀測空間（`observations.py`, Table 8）**：
   - 本體感覺 $o^p_t \in \mathbb{R}^{72}$：`[ω_t(3), g_t(3), u_t(3), θ_t(21), θ̇_t(21), a_{t-1}(21)]`，含觀測雜訊；歷史堆疊 $o^p_{t-4:t} \in \mathbb{R}^{5\times 72}$（`h=5`）。
   - 深度圖 $I_t \in \mathbb{R}^{1\times 36\times 36}$。
   - 特權狀態 $s_t \in \mathbb{R}^{375}$：`[o^p_t(72), v_t(3), v^f_t(6), c_t(2), p^h_t(6), p^f_t(6), H^b_t(180), H^f_t(100)]`。手部位置 $p^h_t$ 取雙手腕末端中心在 base frame 座標；足部位置 $p^f_t$ 取雙腳 `ankle_roll_link` 足底中心（`x_offset=+0.038 m, z=-0.068 m`）在 base frame 座標；接觸 $c_t \in \{0,1\}^2$ 依垂直接觸力 $> 1.0\text{ N}$ 判定；足底高度圖 $H^f_t$ 採樣自足底中心周圍 `22.5×10 cm`（`10×5` 點，間距 `2.5 cm`）。
   - AMP 單幀特徵 $s^{\text{amp}}_t \in \mathbb{R}^{63}$：`[g_t(3), v_t(3), ω_t(3), θ_t(21), θ̇_t(21), p^h_t(6), p^f_t(6)]`（註：按 Table 12/Sec. 3.4 維持右腿→左腿→腰→右臂→左臂規範順序），維護 5 幀環形歷史緩衝 $\psi_t \in \mathbb{R}^{315}$。
2. **兩階段指令採樣（`commands.py`, Tables 4 & 5）**：
   - 課程階段：世界 `+x` 軸直行穿越（Slope $v_x \in [-1, 1], \psi_{\text{tar}} \in [-80^\circ, 80^\circ]$；Stairs/Discrete $v_x \in [0, 1.2], \psi_{\text{tar}} \in [-30^\circ, 30^\circ]$；Gap/Platform $v_x \in [0, 1.2], \psi_{\text{tar}} \in [-15^\circ, 15^\circ]$），投射至 base frame 得到 $(v_x^{\text{cmd}}, v_y^{\text{cmd}})$，偏航角速度指令由朝向誤差比例控制並裁切至 $[-1.0, 1.0]\text{ rad/s}$。
   - 突破最高難度且離開地塊後：在 base frame 均勻採樣 Table 5 全向指令 $v_x^{\text{cmd}} \in [-1, 1]$、$v_y^{\text{cmd}} \in [-0.4, 0.4]$、$\omega_z^{\text{cmd}} \in [-1.2, 1.2]$。
3. **完整獎勵、DR、終止與課程（`rewards.py`, `randomization.py`, `terminations.py`, `curriculum.py`）**：
   - 嚴格實作 Table 6 & 7 全部 **20 項運動獎勵**（見 `RL_TASK_SETUP_AND_DEVIATIONS.md` 完整公式表）+ Foothold 支撐缺損獎勵 $r^f_t$（Eqs. 2–3，$\varepsilon_h=0.03\text{ m}$、`5×5` 確定性離散高斯加權網格覆蓋 $\hat{\mu}\pm 2\hat{\sigma}$、`global_mean_level ≤ 2` 時僅計接觸腳實際缺損、`> 2` 永久開啟擺動想像、Slope 地形強制 $\tilde{\rho}_{i,t}=0$）+ AMP 風格獎勵 hook（`use_amp=False` 時回傳 `0.0`）。
   - 嚴格實作 Table 10 全部 15 項動力學與感測器隨機化。
   - Appendix A.7 五項終止條件：時長 `20.0 s`、地形邊界出界、非足部連桿接觸力 $> 1.0\text{ N}$、姿態失穩 $|\text{roll}| > 1.0\text{ rad}$ 或 $|\text{pitch}| > 1.2\text{ rad}$、Gap 地形足部墜落 $z_{\text{foot}} < z_{\text{ground\_ref}} - 0.15\text{ m}$。
   - Rudin `[53]` 課程規則：x 向位移 $> 4.0\text{ m}$ 升級、$< 0.5 \times \text{expected\_dist}$ 降級；DDP 下每次重置／訓練步結束透過 `all_reduce` 同步 `global_mean_level`。

---

### Phase 4：等變網路與核心演算法模組

1. **群對稱算子（`symmetry.py`, Appendix B.1 & Table 12）**：
   - 實作全部對合算子 $M_c, M_p, M_v, M_o, M_s, M_a, M_{2D}$、時間歷史重組映射 $T: \mathbb{R}^{h\times 72} \to \mathbb{R}^{84\times h}$（兩分支各 42 維）以及對稱拼接 $u \oplus v = [u_L, v_L, u_R, v_R]$。
   - 確保潛在向量 $\hat{z}_t = [\hat{z}^f_t(16), \hat{z}^b_t(16), \hat{z}^p_t(16)]$ 對 3 個 16 維子頭各自套用 $M_c$（每頭為 `[8_L, 8_R]`）。
2. **$C_2$ 等變網路層與雙支編碼器（`equivariant_layers.py`, `encoder.py`, Appendix B.2 & Table 8）**：
   - `EquivariantLinear`（$W = [[A, B],[B, A]],\ b = [a, a]$）、`EquivariantMLP`、`EquivariantGRU(256)`（全部 6 個線性閘門為等變線性層）。
   - `EquivariantLiftConv2d`（`1 -> 32`, `k=8, s=4, pad=0` → `8×8`）與兩層 `EquivariantNonLiftConv2d`（`32 -> 64`, `k=4, s=2, pad=0` → `3×3`；`64 -> 128`, `k=3, s=2, pad=0` → `1×1`），完全無須 padding 即滿足 Lemma B.4 整除對齊與 Corollary B.8。
   - `Proprioception Encoder`: `EqMLP[512, 256, 128] -> 128`（輸入重組後 `420` 維 `T(o^p_{t-4:t})`）。
   - `Temporal & Fusion`: `EqGRU(256)` 接 `Fusion EqMLP[512, 256, 128] -> 48`（拆分為 $\hat{z}^f_t(16), \hat{z}^b_t(16), \hat{z}^p_t(16)$，其中 $\hat{z}^p_t$ 採 VAE $(\mu_p, \log\sigma_p)$ 重參數化輸出）。
   - **三組訓練用輔助解碼器（ELU）**：`Decoder_p` ($\hat{z}^p_t \to \hat{o}^p_{t+1}$, `MLP[64, 128]`)、`Decoder_f` ($\hat{z}^f_t \to \hat{H}^f_t$, `MLP[64, 128]`)、`Decoder_b` ($\hat{z}^b_t \to \hat{H}^b_t$, `MLP[128, 256]`)。
   - `VelocityEstimator`：`MLP[512, 256, 128] -> 3`（ELU），輸入時間窗本體感覺輸出 $\hat{v}_t \in \mathbb{R}^3$。
3. **MoE Actor、Multi-Critic、Foothold 與 Multi-Discriminator AMP（`moe_actor.py`, `multi_critic.py`, `foothold.py`, `amp.py`）**：
   - `MoEActor`：輸入 $o^a_t = [o^p_t, \hat{v}_t, \hat{z}_t] \in \mathbb{R}^{123}$；5 個 Expert `MLP[1024, 512, 128] -> 21` (ELU) + Gate `MLP[128] -> 5` (ELU + Softmax) + 可學習動作標準差（下限 `min_std = 0.2`）。
   - `MultiCritic`：3 個獨立 `MLP[512, 256, 128] -> 1` (ELU)，輸入 $s_t \in \mathbb{R}^{375}$。
   - `FootholdImaginationModel`：`MLP[256, 128] -> 6` (ELU)，輸入 `[s_t(375), a_t(21)]`，輸出兩足 $(\hat{\mu}_i \in \mathbb{R}^2, \log\hat{\sigma}_i \in \mathbb{R})$（$\hat{\sigma}_i$ clamp 在 `[0.01, 0.30] m`），以 Eq. 1 高斯 NLL 訓練。
   - `TerrainMultiDiscriminatorAMP`：5 個 `MLP[512, 256, 128] -> 1` (ReLU)，輸入 5 幀 315 維 $\psi_t$；實作 LSGAN 損失、單側梯度懲罰 $w^{\text{gp}}=20.0$、權重衰減 `1e-4` 與標準化 `MotionClipDataset`（可讀取自訂 `.npz` 軌跡並隨機採樣 5 幀視窗）。當 `use_amp=False` 時所有前向與更新路徑完全旁路。

---

### Phase 5：單階段訓練器、DDP、ONNX 匯出與論文評測

1. **Rollout Storage 與反向掃描未來接觸標註（`storage.py`）**：
   - 每輪儲存 `24 steps × num_envs_per_gpu`。
   - 收集完畢後對每隻腳 $i \in \{1, 2\}$ 執行反向時間掃描（$t = T-1 \to 0$，遇 `done` 重置有效未來接觸）：將首次有效未來接觸世界位置轉回步 $t$ 的 base frame 得到 $p^*_{i,t} \in \mathbb{R}^2$ 並設定 `foothold_valid_mask[i, t]`。
2. **SsrPPO 更新（`ppo_ssr.py`）**：
   - **多 Critic GAE**（$\gamma = 0.99, \lambda = 0.95$）：分別計算與正規化 $\hat{A}_l, \hat{A}_f, \hat{A}_s$，合成 $A = w_l \hat{A}_l + w_f \hat{A}_f + w_s \hat{A}_s$（`use_amp=False` 時 $w_s = 0.0$）。
   - **Latent-Space 對稱擴增**：對 PPO mini-batch 內 `(o^p_t, v̂_t, ẑ_t, s_t, a_t, logπ_old, A, R_l, R_f, R_s)` 套用 $(M_p, M_v, M_o, M_s, M_a)$ 生成鏡像樣本拼成 `2×` batch，與 $(\hat{z}_t, \hat{v}_t)$ 均已 `.detach()` 隔離 PPO 梯度。
   - **4 個獨立 Adam 優化器（Table 9, `lr=5e-4`）**：
     1. `opt_ppo`：MoE Actor + 3× MultiCritic（`clip=0.2, value_loss_coef=1.0, entropy_coef=0.005, max_grad_norm=1.0`，自適應 KL 學習率 `desired_kl=0.01`，DDP 跨卡 `all_reduce` KL 後調整）；
     2. `opt_encoder_est`：Equivariant Encoder + 3 Decoders + VelocityEstimator（損失權重：$H^b$ `2.0`、$H^f$ `1.0`、$o^p_{t+1}$ `5.0`、KL `1.0`、速度 `2.0`）；
     3. `opt_foothold`：Foothold Imagination Model（於有效 $p^*_{i,t}$ 上最小化 Eq. 1 NLL）；
     4. `opt_amp`：5 個 AMP 鑑別器（`weight_decay=1e-4`，僅在 `use_amp=True` 時執行）。
3. **訓練迴圈、腳本與 DDP（`trainer.py`, `distributed.py`, `scripts/`）**：
   - Checkpoint 完整保存全部模組、4 組 optimizer states、`foothold_active` 狀態與全域步數以支援無縫續訓。
   - `scripts/train.py`：支援單卡預設訓練、本機快速煙霧參數（`--num-envs 64 --max-iterations 10`）與 4 卡伺服器訓練：
     ```bash
     # 預設單卡訓練
     uv run python scripts/train.py --num-envs 4096 --max-iterations 20000

     # 4× RTX 6000 Ada Pro 多卡 DDP 訓練（自動每卡 1024 envs = 總計 4096 envs）
     uv run torchrun --standalone --nproc-per-node=4 scripts/train.py \
       --num-envs 4096 --max-iterations 20000 --use-amp false
     ```
   - `scripts/eval.py`：復現論文 Sec. 4 / Table 2 / Figs. 5–6 評測協議（每地形 1,000 randomized trials、20 s、1.0 m/s 前進指令）並統計 5 項指標：**SR**（Success Rate）、**SFR**（Safe Foothold Rate）、**MSR**（Motion Symmetry Ratio）、**AP**（Average Power）、**PFCF**（Peak Foot Contact Force）。
   - `scripts/export_onnx.py`：將推論專用模型（Equivariant Encoder + Velocity Estimator + MoE Actor 均值分支）匯出為單一 ONNX 計算圖，並驗證與 PyTorch 輸出最大誤差 $< 10^{-6}$。

---

## 4. 分階段驗證計畫（Verification Plan）

所有自動化單元與整合測試皆於本機（RTX 4090 Laptop 16 GiB）透過 `uv run pytest` 執行通過，完整訓練則於 4× RTX 6000 Ada Pro 進行吞吐與長程收斂驗證：

| 階段 | 測試檔案與指令 | 驗證標準 |
| :--- | :--- | :--- |
| **Phase 1** | `uv run pytest tests/test_x2_robot.py` | 關節嚴格為 21 DoF（無頭部/腰 pitch-roll/手腕）；合併後總質量與官方 `x2_ultra.xml` 誤差 $< 10^{-4}\text{ kg}$；21 軸鏡像符號正確；`HOME_KEYFRAME` 零動作站立 2 s 不倒且骨盆高度約 `0.66–0.68 m`；降面自遮擋網格總三角形 `< 15,000`。另產出相機掛載與視錐圖人工對照 [robot_camera_mount.png](robot_camera_mount.png)。 |
| **Phase 2** | `uv run pytest tests/test_terrains_and_heights.py tests/test_warp_depth.py` | 5 地形 × 20 等級幾何與碰撞正常；`TerrainBroadphase` 4096 envs 建立零溢位；2.5 cm 高度柵格與真值誤差 $< 10^{-3}\text{ m}$；Algorithm 1 深度渲染與解析射線誤差 $< 10^{-3}\text{ m}$、自遮擋遮罩準確標記肢體並施加 `0.1 m` 雜訊；產出 36×36 深度圖視覺檢查。 |
| **Phase 3** | `uv run pytest tests/test_rewards_and_foothold.py` | 20 項運動獎勵數值有限、量綱與正負號嚴格符合 Tables 6–7；反向接觸掃描正確產生 base-frame $p^*_{i,t}$；支撐缺損在平面為 `0`、半懸空階梯邊緣約 `0.5`、Slope 強制為 `0`；Appendix A.7 全部終止條件可獨立觸發。 |
| **Phase 4** | `uv run pytest tests/test_symmetry_equivariance.py tests/test_amp_module.py` | 所有鏡像算子滿足對合性質 $M^2 = I$（誤差 `0`）；全 `EquivariantEncoder` 等變誤差 $\|E(M_p o^p, M_{2D} I) - M_o E(o^p, I)\|_\infty < 10^{-5}$；`EqCNN` 空間輸出精確為 `1×1` 無 padding；AMP 5 鑑別器在合成動作資料下 LSGAN + GP 損失可收斂、獎勵介於 `[0, 1]`，且 `use_amp=False` 完全旁路。 |
| **Phase 5** | `uv run pytest tests/test_env_and_trainer_smoke.py tests/test_metrics_eval.py` | 本機 `num_envs=64` 連續跑通 10 iterations（涵蓋 Foothold `≤2` 與 `>2` 切換、存檔/續訓）；2-rank DDP 煙霧測試跨卡權重與 `global_mean_level` 完全同步；ONNX 匯出與 PyTorch 輸出誤差 $< 10^{-6}$；`eval.py` 產出全部 5 項論文指標。 |
| **4× Ada 6000 Pro 驗收** | `torchrun --standalone --nproc-per-node=4 scripts/train.py --num-envs 4096` | 4 卡運行無 VRAM OOM、無 broadphase 溢出、吞吐率穩定、TensorBoard 正確記錄平均地形等級爬升與 Foothold 永久啟動時間點。 |
