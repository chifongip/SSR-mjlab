# SSR: Scaling Surefooted and Symmetric Humanoid Traversal Toward the Open World

**Ruiqi Yu**<sup>1∗</sup> **Yiwen Wang**<sup>1∗</sup> **Yuan Hao**<sup>1</sup> **Jun Wu**<sup>1,2</sup> **Qiuguo Zhu**<sup>1†</sup>

<sup>1</sup>Zhejiang University

<sup>2</sup>Zhejiang Key Laboratory of Additive Manufacturing Technology and Equipment

![](images/page_0_image_4.webp)

Figure 1: SSR enables surefooted and symmetric humanoid traversal across diverse human environments. Driven by egocentric vision, the robot reliably traverses grassy slopes, stairs of varying sizes and structures, steps onto high platforms, and crosses wide gaps. Throughout long-horizon traversal, it maintains safe foot placement together with coordinated and natural whole-body motion.

**Abstract:** Advancing humanoid traversal toward the open world is key to practical deployment in human environments, but remains challenging. The robot must use vision to ensure safe and reliable foot placement on heterogeneous terrain during highly dynamic motion, while producing coordinated, natural whole-body behaviors. We propose **SSR**, an efficient end-to-end framework for egocentric vision-based humanoid traversal that jointly learns these capabilities. SSR introduces imagined foothold guidance, which learns to model forthcoming swing-foot contacts and evaluates their support to guide pre-touchdown swings toward stable regions, reducing edge slips. It further employs equivariant latent-space symmetry augmentation to efficiently induce bilateral coordination under high-dimensional visual observations, and uses terrain-specific multi-discriminator motion priors to encourage human-like behavior across scenes. Extensive experiments show that SSR achieves safe, stable, and high-quality locomotion on diverse real-world terrains, including stairs with varied structures and extreme challenges such as wide gaps and high platforms, while enabling reliable long-horizon traversal in diverse outdoor environments. Project website: [https://ssr-humanoid.github.io/](https://ssr-humanoid.github.io/).

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280"><sup>∗</sup>Equal contribution</span></small>

<small><span class="docvortex-page-footnote" data-block-type="page_footnote" style="color:#6b7280">†Corresponding author</span></small>

**Keywords:** Open-World Humanoid Traversal, Safe Foot Placement, Equivariant Symmetry Learning

## 1 Introduction

Deploying humanoids in human environments requires traversing heterogeneous terrains with agile, stable, and natural whole-body motion, from everyday stairs to wide gaps and high platforms [1]. This demands that the robot perceive changing surroundings, place each step within safe support regions, and maintain coordinated, human-like behavior throughout long-horizon locomotion [2].

Recent learning-based humanoid locomotion methods leverage onboard perception to adapt to terrain changes. Among them, policies conditioned on egocentric depth images are especially promising for dynamic real-world scenes, as they avoid explicit, noise-sensitive mapping [3, 4, 5, 6]. However, turning such perception into robust traversal across diverse human environments remains an open challenge. The policy must infer local terrain structure from visual cues and convert this understanding into reliable foothold decisions. This is critical for flat-footed humanoids, since stepping near terrain edges sharply reduces the available support area and increases the risk of slips or falls. Beyond safety, traversal in human environments also requires coordinated, controllable, and natural whole-body motion. Prior work often introduces symmetry priors [7, 8, 9] or human-motion imitation [10, 11, 12], yet integrating them into egocentric-vision policies can be inefficient and brittle. High-dimensional visual observations make symmetry learning computationally expensive, while terrain-dependent dynamics can destabilize a shared human-like style prior. Overall, an efficient framework that jointly enables safe foot-placement behavior, symmetric and natural whole-body motion, and robust traversal across diverse terrains under vision is still lacking.

To address these challenges, we propose **SSR**, a unified single-stage end-to-end reinforcement learning (RL) framework for vision-based humanoid traversal in complex real-world environments. SSR learns directly from egocentric depth and proprioception to jointly acquire reliable foot placement and high-quality whole-body motion, coupling gait symmetry with human-like behavior.

For safe and accurate foot placement, we first introduce imagined foothold guidance during training. It learns to model forthcoming swing-foot contacts and evaluates their local support before touchdown, converting sparse contact-time safety assessment into dense predictive guidance. Unlike prior methods that assess foothold safety only at or after contact, leaving swing-phase actions with delayed feedback [3, 4, 13], this imagined interaction enables the policy to steer the foot early toward flat and well-supported regions, thereby reducing edge contacts, slips, and falls.

To efficiently acquire coordinated whole-body motion, we develop equivariant latent-space symmetry augmentation. It applies mirror transformations to compact latent representations rather than high-dimensional visual observations. Compared with input-level augmentation and symmetry regularization, as well as strict equivariant architectures [8, 9, 14], this strategy reduces the overhead of symmetry learning for vision-based policies while preserving flexibility for exploration. We further incorporate a terrain-specific multi-discriminator adversarial motion prior [15] to capture terrain-conditioned styles and maintain human-like motion across scenes.

We evaluate SSR in diverse environments. As shown in Fig. 1, the robot robustly traverses slopes, rough ground, and stairs with varied structures. It can climb onto platforms up to 45 cm high, about 1.6× its shank length, and cross gaps as wide as 90 cm. More importantly, these capabilities transfer to complex outdoor scenes and support reliable long-horizon locomotion with precise foot placement, strong bilateral coordination, robust controllability, and natural motion.

In summary, our main contributions are as follows:

1. We present a novel single-stage training framework that jointly learns safe, symmetric, and human-like motion for vision-based humanoid traversal in diverse environments.

2. We introduce imagined foothold guidance, which learns foot-contact foresight, providing dense swing-phase signals for timely correction of unsafe landing decisions and robust foot placement.
3. We develop equivariant latent-space augmentation for efficient symmetry learning, and combine it with terrain-specific style priors to jointly improve whole-body motion quality.
4. We validate the learned policy through extensive indoor and outdoor experiments, demonstrating agile and reliable humanoid locomotion over heterogeneous and challenging terrains in human environments.

## 2 Related Work

**Learning Perceptive Humanoid Locomotion.** Data-driven RL has advanced humanoid locomotion under complex contact dynamics and environmental variation [1, 16, 17], and exteroceptive sensing lets controllers adapt to terrain before touchdown. Earlier methods construct height maps from LiDAR and odometry [18, 19, 20, 21], but depend on accurate localization and are sensitive to latency, drift, limited update rates, and occlusion. Recent approaches infer terrain directly from egocentric depth images [3, 4, 5, 22, 23], reducing reliance on mapping. However, many vision-based humanoid systems still target structured settings or require multi-stage pipelines, expert distillation, or dedicated depth modeling and augmentation [5, 17, 24, 25, 26]. In contrast, we learn a unified traversal policy from egocentric vision in a single-stage framework for diverse unstructured terrains.

**Safe Foot Placement.** Classical footstep control methods decompose locomotion into perception, planning, and tracking [27, 28, 29]. While effective in specific settings, they rely on hand-crafted design and conservative assumptions. RL-based methods learn foot placement end to end by tracking planner-generated footholds [30, 31, 32, 33] or penalizing unsafe landing regions [3, 4, 13, 34]. Yet these signals are often sparse, appearing only at or after contact, weakening swing-phase guidance and training efficiency [16, 35]. Liu et al. [25] densify learning by swing-trajectory tracking, but still depend on rule-based foothold generation and focus on stairs. Zhu et al. [36] reward derived foothold actions to improve landing quality. We learn to imagine future footholds during swing, assessing support before touchdown to guide flatter, safer landings without planners or edge detection.

**Symmetry Learning in Legged Locomotion.** High-quality humanoid traversal requires coordinated bilateral motion. Prior work exploits morphological symmetry via data augmentation or regularization [8, 9, 14, 37], but under visual inputs with short-term memory, these methods require mirrored forward passes on high-dimensional inputs or mirrored hidden-state rollout, increasing computational and memory cost. Strictly equivariant architectures reduce this overhead [7], but may limit symmetry breaking near neutral states for gait exploration [38]. We use an equivariant encoder to move augmentation into latent space, balancing efficiency and flexibility in symmetry learning.

## 3 Method

Our goal is safe and high-quality humanoid traversal over diverse unstructured terrains directly from proprioception and raw depth in a unified, efficient framework. SSR achieves this with imagined foothold guidance for dense pre-contact swing correction (Sec. 3.2), equivariant latent-space symmetry augmentation for efficient bilateral gait learning via compact latent mirroring (Sec. 3.3), and cross-terrain motion priors for human-like whole-body behavior (Sec. 3.4). Fig. 2 summarizes SSR.

## 3.1 Single-Stage Learning of Generalizable Traversal Skills

We formulate humanoid locomotion as a partially observable Markov decision process (POMDP) and optimize the policy with PPO [39] under an asymmetric actor-critic architecture [40].

**Observations and Action.** At timestep t, the policy receives proprioceptive and visual inputs. The proprioception $\mathbf{o}_t^p\in \mathbb{R}^{72}$ includes base angular velocity $\omega_{t}$, projected gravity $\mathbf{g}_t$, velocity commands $\mathbf{u}_t$, joint positions $\theta_{t}$, joint velocities $\dot{\theta}_t$, and previous action $\mathbf{a}_{t-1}$. We stack a short history $\mathbf{o}_{t - h + 1:t}^{p}$ to reduce partial observability. Together with the depth image $\mathbf{I}_t\in \mathbb{R}^{36\times 36}$, this forms the policy observation $\mathbf{o}_t = (\mathbf{o}_{t - h + 1:t}^p,\mathbf{I}_t)$, which maps to actuated joint position targets $\mathbf{a}_t\in \mathbb{R}^{21}$. The critic additionally uses privileged information, including ground-truth base velocity $\mathbf{v}_{t}$, foot velocities $\mathbf{v}_{t}^{f}$, contact states $\mathbf{c}_{t}$, limb positions $\mathbf{p}_{t}^{h}$ and $\mathbf{p}_t^f$, and height maps around the feet and body, $\mathbf{H}_{t}^{f}$ and $\mathbf{H}_t^b$.

![](images/page_3_image_0.webp)

<details>
<summary>flowchart</summary>

This diagram summarizes the SSR framework: a recurrent encoder, estimator, and MoE actor trained with foothold guidance, latent symmetry augmentation, and terrain-specific AMP.
</details>

Figure 2: Overview of the SSR framework. The policy combines a recurrent equivariant encoder, an estimator, and a MoE actor to learn unified traversal across terrains from egocentric depth images and temporal proprioception. During training, SSR learns surefooted, symmetric, and human-like motion through three mechanisms: (a) imagined foothold guidance for dense pre-contact swing correction, (b) equivariant latent augmentation for efficient symmetry learning, and (c) terrain-specific multi-discriminator AMP.

**Policy Architecture.** Our policy comprises a recurrent cross-modal encoder, a motion-state estimator, and a MoE actor [41, 42]. The encoder extracts compact robot-environment context for environmental awareness and adaptability [43, 44]. It encodes the image with a convolutional neural network (CNN) and temporal proprioception with a multi-layer perceptron (MLP), then fuses them with a gated recurrent unit (GRU) into a latent representation with three heads, $\hat{\mathbf{z}}_t = [\hat{\mathbf{z}}_t^f, \hat{\mathbf{z}}_t^b, \hat{\mathbf{z}}_t^p]^{\top}$. Here, $\hat{\mathbf{z}}_t^f$ and $\hat{\mathbf{z}}_t^b$ capture foot- and base-centric terrain geometry and decode $\hat{\mathbf{H}}_t^f$ and $\hat{\mathbf{H}}_t^b$ [45], while $\hat{\mathbf{z}}_t^p$, learned with a variational autoencoder (VAE), predicts next proprioception $\hat{\mathbf{o}}_{t + 1}^{p}$ to model system dynamics [40]. A separate MLP estimator predicts base velocity $\hat{\mathbf{v}}_t$ from temporal proprioception. During training, they are optimized with a hybrid prediction loss. We further impose mirror equivariance on the encoder to support symmetry learning in Sec. 3.3. The actor takes current proprioception, $\hat{\mathbf{v}}_t$, and $\hat{\mathbf{z}}_t$ as input, allowing one policy to represent terrain-dependent motion modes.

**Reward Functions.** We group the objective into $r^{l}$ for task-oriented objectives, $r^{f}$ for foothold guidance, and $r^{s}$ for human-like motion style. We use three critics to improve estimation of corresponding value functions [46, 47]. See detailed reward definitions in Appendix A.3.

## 3.2 Imagined Foothold Guidance for Foresighted Foot Placement Correction

**Imagining Future Footholds During Swing.** During training, a foothold imagination model learns to map privileged state $\mathbf{s}_{t}$ and action $\mathbf{a}_{t}$ to a prospective contact distribution $\hat{\mathbf{F}}_t = \{\hat{F}_{i,t}\}_{i = 1}^2$. For foot $i$, $\hat{F}_{i,t} = (\hat{\pmb{\mu}}_{i,t}, \hat{\sigma}_{i,t})$ parameterizes a Gaussian imagined-contact distribution in the current base frame: $q_{i,t}(\mathbf{p}) = \mathcal{N}(\mathbf{p};\hat{\boldsymbol{\mu}}_{i,t},(\hat{\sigma}_{i,t})^{2}\mathbf{I})$, where $\hat{\mu}_{i,t}\in\mathbb{R}^{2}$ denotes the anticipated contact location and $\hat{\sigma}_{i,t}\in\mathbb{R}$ captures uncertainty. This probabilistic form yields smoother support estimates over the imagined landing region. The supervision target $\mathbf{p}_{i,t}^{*}$ is foot i's first valid future contact location, expressed in base frame. We train the model with the Gaussian negative log-likelihood:

$$
\mathcal {L} _ {\mathrm{pred}} = - \sum_ {i = 1} ^ {2} \log q _ {i, t} (\mathbf {p} _ {i, t} ^ {*}) \propto \sum_ {i = 1} ^ {2} (\frac {| | \mathbf {p} _ {i , t} ^ {*} - \hat {\boldsymbol {\mu}} _ {i , t} | | _ {2} ^ {2}}{2 (\hat {\sigma} _ {i , t}) ^ {2}} + 2 \log \hat {\sigma} _ {i, t}). \tag {1}
$$

Early instability reduces valid targets as frames without future contact are omitted. We therefore use global mean terrain level as a reliability proxy and permanently activate guidance upon exceeding 2.

**Guiding Safer Swings Before Touchdown.** Given the imagined landing distribution, we form the guidance signal by measuring the unsupported fraction within a sole-covered region. Let $\mathbf{H}^f (\mathbf{p}) = \{h_k(\mathbf{p})\}_{k = 1}^n$ denote the height map of a 22.5 cm ×10 cm sole patch centered at $\mathbf{p}\in\mathbb{R}^{2}$ , sampled every 2.5 cm. Here, $h_{k}(\mathbf{p})$ is the terrain height at $\mathbf{p} + \delta_k$ and $\delta_{k}$ is the k-th offset. We define support deficiency at foothold p as:

![](images/page_4_image_1.webp)

Figure 3: Imagined foothold guidance. We measure support deficiency over a sole-sized terrain patch. During swing, a foothold imagination model anticipates future-contact distributions for pre-contact dense guidance.

$$
\rho (\mathbf {p}) = 1 - \frac {1}{n} \sum_ {k = 1} ^ {n} \mathbb {1} \{[ h ^ {f} (\mathbf {p}) - h _ {k} (\mathbf {p}) ] <   \epsilon_ {h} \}, \tag {2}
$$

where $h^f (\mathbf{p})$ is the sole height. For imagined pre-contact locations, we use $h^f (\mathbf{p}) = \max_k h_k(\mathbf{p})$. Larger $\rho(\mathbf{p})$ indicates less support overlap, often near terrain edges or suspended regions. As each foot alternates between stance and swing, we instantiate this foothold guidance in the RL objective:

$$
r _ {t} ^ {f} = \exp (- (\sum_ {i = 1} ^ {2} \tilde {\rho} _ {i, t}) ^ {2} / \sigma_ {f}), \quad \tilde {\rho} _ {i, t} = c _ {i, t} \rho (\mathbf {p} _ {i, t}) + (1 - c _ {i, t}) \mathbb {E} _ {\mathbf {p} \sim q _ {i, t}} \rho (\mathbf {p}), \tag {3}
$$

where $c_{i,t}$ indicates whether foot i is in stance. Stance feet are evaluated at current contacts, while swing feet use expected deficiency under the imagined-contact distribution $q_{i,t}$ , approximated with discrete Gaussian-weighted samples. This formulation converts touchdown-only safety signals into dense pre-contact guidance, encouraging earlier foot-placement correction before touchdown.

## 3.3 Efficient Symmetry Learning with Equivariant Latent-Space Augmentation

Input-level symmetry augmentation is costly for visual recurrent policies, as each mirrored sample entails re-encoding the depth image and rolling out a mirrored memory state. We instead encode the original observation once and augment the compact actor input. The key requirement is a mirror-equivariant encoder, so that mirroring the latent is equivalent to encoding the mirrored observation.

**Mirror Transformations.** Let $\mathcal{M}_o$, $\mathcal{M}_s$, and $\mathcal{M}_a$ denote mirror transformations for actor observation, privileged state, and action. Since $\mathbf{o}_t^a = [\mathbf{o}_t^p, \hat{\mathbf{v}}_t, \hat{\mathbf{z}}_t]^{\top}$, $\mathcal{M}_o$ combines the physical proprioceptive and velocity transforms $\mathcal{M}_p$ and $\mathcal{M}_v$ with the latent transform $\mathcal{M}_c$. For latent variables without predefined mirror signs, we impose a symmetry-structured representation: each head $\hat{\mathbf{z}}_t^{(k)}$, $k\in \{f,b,p\}$, is organized as paired left-right channel groups, and $\mathcal{M}_c$ swaps the two groups. Detailed component-wise rules are listed in Appendix B.1.

**Equivariant Latent Encoding.** To make this latent transform valid, the encoder must map mirrored observations to mirrored latents. We first organize its inputs into symmetry-structured form: a fixed operator $\mathcal{T}$ reorganizes temporal proprioception as $\bar{\mathbf{o}}_t^p = \mathcal{T}(\mathbf{o}_{t - h + 1:t}^p)$, while the first CNN layer lifts the image into paired channels. Inspired by Cesa et al. [48], we then implement the MLP, CNN, and GRU with equivariant linear or convolutional layers. For each head $E_{\phi}^{(k)}$

$$
E _ {\phi} ^ {(k)} (\mathcal {M} _ {c} \bar {\mathbf {o}} _ {t} ^ {p}, \mathcal {M} _ {\mathrm{2D}} \mathbf {I} _ {t}) = \mathcal {M} _ {c} E _ {\phi} ^ {(k)} (\bar {\mathbf {o}} _ {t} ^ {p}, \mathbf {I} _ {t}), \tag {4}
$$

where $\mathcal{M}_{2\mathrm{D}}$ denotes horizontal reflection. Thus, the encoder compresses original inputs into a low-dimensional latent that supports channel-swap mirroring. Appendix B.2 gives the construction and proof.

![](images/page_4_image_13.webp)

<details>
<summary>flowchart</summary>

This flowchart illustrates a neural network architecture for symmetry structuring and latent-space augmentation, showing data flow from input through convolutional layers to model output.
</details>

Figure 4: Equivariant latent-space augmentation. We form symmetry-structured inputs and build the encoder from equivariant linear and convolutional layers, allowing each latent head to be mirrored by $\mathcal{M}_{c}$

**Latent-Space Symmetry Augmentation.** During training, the encoder runs only on the original observation. We then mirror the compact actor observation, privileged state, and action: $\mathbf{o}_{t}^{a,g} =$ $\mathcal{M}_o\mathbf{o}_t^a,\mathbf{s}_t^g = \mathcal{M}_s\mathbf{s}_t$ , and $\mathbf{a}_t^g = \mathcal{M}_a\mathbf{a}_t$ . This gives a mirrored trajectory $\tau^g = (\mathbf{o}_0^{a,g},\mathbf{s}_0^g,\mathbf{a}_0^g,r_0\dots)$ which is appended to the original rollout τ for PPO updates [8]. Compared with input-level augmentation, this avoids mirrored image encoding and recurrent hidden-state rollout, reducing memory and time while retaining flexible symmetry learning.

## 3.4 Cross-Terrain Motion Priors with Multiple Discriminators

To encourage terrain-appropriate motion style, we employ multiple discriminators [15], one for each terrain type i. Each $D_{i}$ models terrain-specific reference motion style from a five-frame history $\psi_{t}$ , where each frame $\mathbf{s}_t^{\mathrm{amp}}\in \mathbb{R}^{63}$ contains projected gravity, base linear and angular velocities, joint positions and velocities, and limb positions. Following AMP [10], $D_{i}$ is trained to distinguish reference from policy motions and produce a style reward that encourages terrain-appropriate natural behavior. We collect motion datasets for each terrain type. See details in Appendix A.8.

## 4 Experiments

## 4.1 Experimental Setup

We evaluate SSR in extensive simulation and real-world experiments to answer three questions:

(1) Can SSR learn a unified policy for high-performance traversal over diverse challenging terrains?
(2) Do the key designs improve motion quality and learning efficiency?
(3) Can the learned policy transfer zero-shot to unseen terrain instances and structures with long-horizon robustness and generalization?

**Training Environment.** We perform single-stage training in Isaac Gym [49] with 4,096 AgiBot X2 humanoids on an NVIDIA RTX 4090 for about 20k iterations. We use NVIDIA Warp [50] to render deployment-consistent depth with terrain and self-occlusion. See Appendices A and C.

**Onboard Implementation.** On the real robot, a waist-mounted Intel RealSense D435i captures forward-facing depth at 60 Hz. Images are downsampled and cropped from $640\times 360$ to $36\times 36$. An onboard Jetson AGX Orin runs network inference and outputs actions at 50 Hz.

**Compared Baselines.** We compare SSR with two perceptive baselines: (1) HPL [3], a multi-stage egocentric vision parkour method; and (2) PIM [18], a single-stage height-map traversal method with a hybrid internal model. We further consider ablations: (3) NoFoothold removes foothold guidance $r^{f}$; (4) NoImgn removes the imagination branch and keeps only the contact-time support assessment in $r^{f};$ (5) NoSym disables data augmentation and uses a non-equivariant encoder; (6) InpSym applies input-level mirroring with a non-equivariant encoder; as its peak memory exceeds 24 GB, this baseline alone was trained on a 48 GB RTX 4090; (7) NoStyle removes the AMP style reward $r^{s}$; and (8) SglDisc replaces multiple terrain-specific discriminators with a shared one.

**Evaluation Metric and Protocol.** We use success rate, defined as the percentage of trials that complete a 20 s traversal without termination, as the primary metric of traversability. In simulation, each method is evaluated over 1,000 randomized trials per terrain under a 1.0 m/s forward command.

## 4.2 Simulation Results

**Overall Traversal Performance.** Fig. 5 shows that SSR outperforms all baselines. It maintains near-100% success across all training difficulties, even on the hardest stairs, where a 22 cm foot has only a 3 cm support margin. It also traverses a 90 cm gap and a 45 cm platform beyond the curriculum range, demonstrating strong geometric adaptability and extrapolation. By contrast, HPL and PIM degrade rapidly as difficulty increases, suggesting that sparse or indirect foothold guidance is insufficient for precise foothold learning in these settings. Ablation results show that all SSR components matter, with the largest drops in NoFoothold and NoImgn, highlighting the importance of reliable foot placement for stable traversal.

![](images/page_6_chart_0.webp)

<details>
<summary>line</summary>

| Distance | Algorithm | Stairs Up Success Rate (%) | Stairs Down Success Rate (%) | Gap Success Rate (%) | High Platform Success Rate (%) |
| --- | --- | --- | --- | --- | --- |
| 12/32 cm | SSR | 100 | 100 | 100 | 100 |
| 12/32 cm | HPL | 100 | 100 | 95 | 100 |
| 12/32 cm | PIM | 100 | 100 | 80 | 100 |
| 12/32 cm | NoFoothold | 100 | 100 | 85 | 100 |
| 12/32 cm | NoImgn | 100 | 100 | 100 | 100 |
| 12/32 cm | NoSym | 100 | 100 | 100 | 100 |
| 12/32 cm | InpSym | 100 | 100 | 100 | 100 |
| 12/32 cm | NoStyle | 100 | 100 | 100 | 100 |
| 12/32 cm | SglDisc | 100 | 100 | 100 | 100 |
| 15/30 cm | SSR | 100 | 100 | 100 | 100 |
| 15/30 cm | HPL | 100 | 100 | 95 | 100 |
| 15/30 cm | PIM | 100 | 100 | 75 | 100 |
| 15/30 cm | NoFoothold | 100 | 100 | 85 | 100 |
| 15/30 cm | NoImgn | 100 | 95 | 95 | 95 |
| 15/30 cm | NoSym | 100 | 95 | 95 | 95 |
| 15/30 cm | InpSym | 100 | 95 | 95 | 95 |
| 15/30 cm | NoStyle | 100 | 95 | 95 | 95 |
| 15/30 cm | SglDisc | 100 | 95 | 95 | 95 |
| 17/27 cm | SSR | 100 | 100 | 100 | 100 |
| 17/27 cm | HPL | ~98 | ~98 | ~85 | ~85 |
| 17/27 cm | PIM | ~98 | ~75 | ~35 | ~95 |
| 17/27 cm | NoFoothold | ~98 | ~82 | ~25 | ~45 |
| 17/27 cm | NoImgn | ~98 | ~68 | ~25 | ~45 |
| 17/27 cm | NoSym | ~98 | ~68 | ~25 | ~45 |
| 17/27 cm | InpSym | ~98 | ~68 | ~25 | ~45 |
| 17/27 cm | NoStyle | ~98 | ~68 | ~25 | ~45 |
| 17/27 cm | SglDisc | ~98 | ~68 | ~25 | ~45 |
| 20/25 cm | SSR | 100 | 100 | ~98 | ~98 |
| 20/25 cm | HPL | ~72 | ~58 | ~52 | ~22 |
| 20/25 cm | PIM | ~68 | ~35 | ~62 | ~62 |
| 20/25 cm | NoFoothold | ~82 | ~73 | — | — |
| 20/25 cm | NoImgn | ~92 | ~68 | — | — |
| 20/25 cm | NoSym | — | — | — | — |
| 20/25 cm | InpSym | — | — | — | — |
| 20/25 cm | NoStyle | — | — | — | — |
| 20/25 cm | SglDisc | — | — | — | — |
</details>

Figure 5: Traversal performance across terrains and difficulty levels in simulation. Top row compares SSR with prior methods, and bottom row reports ablation results. ⋆ denotes difficulties beyond the training curriculum.

**Safer Foot Placement via Imagined Foothold Guidance.** We evaluate safe foot placement with two metrics: safe foothold rate (SFR), the fraction of footholds with support ratio above 75%, and mean support ratio (MSR), averaged over footholds. The support ratio is one minus support deficiency in Sec. 3.2. As shown in Fig. 6, SSR achieves the highest SFR on all terrains, indicating consistently safer contacts. Even on terrains requiring precise landing such as stairs down and gap, it concentrates footholds within valid support regions. The checkpoint-wise MSR curves further show SSR reaches 75% earliest, reflecting better learning efficiency. In contrast, NoFoothold produces more aggressive gaits and the lowest safety. NoImgn uses only contact-time assessment, so swing correction is often delayed until the foot nears the ground and contacts remain edge-biased. These results show that guidance from imagined future contacts improves credit assignment for swingphase decisions, yields consistently supported landings, and accelerates safe traversal learning.

![](images/page_6_image_4.webp)

Figure 6: Ablation study of safe foot placement learning. (a) Foothold distributions on stairs down and gap, smoothed with kernel density estimation (KDE). For each terrain, (b) the safe foothold rate (SFR); and (c) the mean support ratio (MSR) versus training iterations, evaluated using checkpoints saved every 100 iterations, with the dashed line marking the first point at which the MSR reaches 75%.

**Bilateral Coordination via Efficient Latent-Space Symmetry Augmentation.** Fig. 7(a) and 7(b) show that symmetry augmentation improves controllability and bilateral coordination. With eight-direction velocity commands, SSR tracks more accurately and, under bidirectional yaw-rate commands, stays more localized during in-place turning, with nearly mirror-symmetric trajectories. NoSym instead accumulates drift and left-right imbalance, revealing direction-dependent biases and fixed lead-leg dominance. In contrast, SSR supports both left- and right-foot-led traversal, indicating stronger bilateral skill acquisition. Fig. 7(c) further evaluates training efficiency. Compared with InpSym, SSR achieves higher returns within the same training time, reaches maximum difficulty earlier, and reduces GPU memory from 28.8 GB to 23.7 GB (18%), making training feasible on one RTX 4090. This gain comes from mirroring a compact latent rather than high-dimensional inputs, avoiding extra encoding passes and hidden-state rollouts. Overall, equivariant latent-space augmentation scales symmetry-driven high-quality locomotion to visual recurrent policy learning.

![](images/page_7_image_0.webp)

Figure 7: Ablation study of symmetry learning. (a) Trajectories under eight linear-velocity and two in-place yaw-rate commands. (b) SSR shows either-leg-led traversal on gaps and platforms, indicating bilateral balance. (c) Training-time curves of episodic return and maximum-terrain-level reach rate, with peak GPU memory.

**Human-Like Motion via Terrain-Specific Style Priors.** Human-like legged locomotion is associated with low mechanical cost and smooth contacts [51, 52]. We therefore report average

<table><tr><td rowspan="2">Method</td><td colspan="2">Stairs Up</td><td colspan="2">Stairs Down</td><td colspan="2">Gap</td><td colspan="2">High Platform</td></tr><tr><td>AP (W)</td><td>PFCF (N)</td><td>AP (W)</td><td>PFCF (N)</td><td>AP (W)</td><td>PFCF (N)</td><td>AP (W)</td><td>PFCF (N)</td></tr><tr><td>SSR</td><td> $381.3 \pm 5.4$ </td><td> $507.7 \pm 12.6$ </td><td> $342.4 \pm 8.6$ </td><td> $519.2 \pm 19.3$ </td><td> $214.4 \pm 5.7$ </td><td> $463.4 \pm 15.3$ </td><td> $253.0 \pm 6.3$ </td><td> $480.4 \pm 14.9$ </td></tr><tr><td>NoStyle</td><td> $451.6 \pm 10.1$ </td><td> $538.5 \pm 13.5$ </td><td> $371.4 \pm 43.5$ </td><td> $555.5 \pm 21.5$ </td><td> $317.0 \pm 6.5$ </td><td> $518.1 \pm 16.6$ </td><td> $292.3 \pm 6.3$ </td><td> $508.7 \pm 16.4$ </td></tr><tr><td>SglDisc</td><td> $391.8 \pm 5.9$ </td><td> $544.7 \pm 9.7$ </td><td> $345.3 \pm 24.3$ </td><td> $549.4 \pm 23.4$ </td><td> $241.1 \pm 7.4$ </td><td> $481.8 \pm 14.7$ </td><td> $258.2 \pm 5.9$ </td><td> $505.8 \pm 16.4$ </td></tr></table>

Table 1: Ablation study of motion quality using average power (AP) and peak foot contact force (PFCF) as proxies. Results are reported as mean±std.

power and peak foot contact force as motion-quality proxies. Table 1 shows that SSR achieves the best overall metrics, indicating lower mechanical cost and softer impacts. Fig. 8 qualitatively illustrates coordinated, natural whole-body motion, including arm swing, across terrains, suggesting better alignment between terrain-specific motion priors and terrain dynamics.

## 4.3 Real-World Results

**Lab-Level Evaluation.** We evaluate SSR’s sim-to-real transfer via zero-shot deployment on the real robot. Table 2 shows high success rates on all terrains, including unseen 90 cm gap and 45 cm platform, close to simulation. To the best of our knowledge, these settings are among the most challenging real-world terrain levels reported for a single traversal policy. Fig. 8 shows consistently precise footholds on flat support regions, coordinated gait, and natural whole-body behavior, jointly improving traversal reliability and motion quality.

**Outdoor Deployment.** We validate SSR in extensive outdoor environments, as shown in Fig. 1 and Fig. 9. In an outdoor industrial-park route, the robot completes a continuous 1.3 km traversal across diverse terrains without a reset or misstep, maintaining safe and coordinated locomotion over 40 min. Fig. 9(b)–(d) further presents three qualitative stress tests. **Perturbation Recovery**: the robot remains stable under horizontal and torsional shaking; when pushed from behind during stair descent, it still lands on the flat tread, showing timely and accurate foothold decisions under limited response time. **Visual Occlusion Adaptation**: under grass-induced occlusion, it shows no obvious gait degradation and actively steers away from poorly observed regions. **Zero-Shot Out-of-Distribution (OOD) Generalization**: despite no prior exposure to perforated grids, slippery trolleys, or movable pallets during training, the policy traverses them stably. On narrow open-riser stairs and spiral stairs, it handles visual interference from holes and handrails, avoids sidewalls that could trap the feet, and adapts to varying stair widths, demonstrating strong generalization to unseen terrain structures.

![](images/page_7_image_9.webp)

Figure 8: Key frames of zero-shot real-world lab-level deployment. SSR enables stair traversal, 90 cm gap crossing, and 45 cm platform climbing with safe foot placement and natural whole-body motion.

<table><tr><td>Terrain</td><td>Settings</td><td>Success Rate</td></tr><tr><td colspan="3">Standard Settings</td></tr><tr><td>Stairs Up</td><td>15 / 30 cm</td><td>100.0% (20/20)</td></tr><tr><td>Stairs Down</td><td>15 / 30 cm</td><td>100.0% (20/20)</td></tr><tr><td>Gap</td><td>80 cm</td><td>95.0% (19/20)</td></tr><tr><td>Platform</td><td>40 cm</td><td>100.0% (20/20)</td></tr><tr><td colspan="3">Hard Settings</td></tr><tr><td>Gap-H</td><td>90 cm*</td><td>85.0% (17/20)</td></tr><tr><td>Platform-H</td><td>45 cm*</td><td>95.0% (19/20)</td></tr></table>

Table 2: Real-world lab-level traversal performance. Success rates are computed over 20 trials per terrain.

![](images/page_8_image_0.webp)

<details>
<summary>text_image</summary>

(a)
1.3 km · 40 min
①
②
(b)
Robustness
Push
Safe landing
(c)
Visual occlusion
(d)
Reliable Traversal
Generalization
③
④
⑤
⑥
Movable pallets
</details>

Figure 9: (a) The humanoid completes a continuous 1.3 km, 40 min long-horizon traversal in an industrial heritage park, reliably crossing stairs of varying sizes, high platforms, rough ground, and grassy slopes. We further test robustness to (b) external disturbances, including wheeled-trolley shaking and pushes on descending stairs, and (c) visual occlusions from tall grass. (d) Zero-shot transfer to OOD terrains, including perforated grid flooring, a slippery trolley, movable forklift pallets, narrow 1.3 m-wide open-riser stairs, and spiral stairs.

**Cross-Platform Validation.** To evaluate embodiment-level applicability, we instantiate SSR on a full-size DEEP Robotics DR02 humanoid. Despite major differences from AgiBot X2, Appendix E reports high DR02 success rates, suggesting that SSR is not tied to a single humanoid platform.

## 5 Conclusion

In this paper, we present SSR, a unified humanoid traversal framework that maps egocentric vision to stable, high-quality whole-body locomotion across heterogeneous terrain in complex human environments. Through imagined foothold guidance, SSR models forthcoming foot-terrain contacts to steer foresighted swing-phase foot-placement correction, enabling precise stepping in dynamic, complex settings. Our framework also leverages equivariant latent-space symmetry augmentation to efficiently learn bilateral coordination, while terrain-specific multi-discriminator AMP further encourages consistently natural motion across terrains. Extensive experiments demonstrate that SSR generalizes surefooted, symmetric, and human-like traversal to a broad spectrum of challenging scenarios, supporting reliable long-horizon real-world deployment.

## 6 Limitations and Future Work

While SSR traverses diverse terrains effectively, several limitations remain. First, its fixed forward-facing depth camera limits perceptual coverage, while severe depth-sensing failures, such as specular reflections under strong sunlight, can still distort local geometry. Multi-view sensing and more robust perceptual embeddings could improve coverage and robustness. Second, the unimodal Gaussian in imagined foothold guidance may not represent multiple separated supports on sparse-foothold terrains such as stepping stones. Mixture models or spatial heatmaps could extend it to multimodal contacts. Third, pronounced embodiment asymmetry or inherently side-specific tasks may violate the mirror-symmetry assumption used for augmentation. Fourth, SSR mainly focuses on foot-ground interaction, leaving upper-body contacts underexplored. Extending the framework to multi-contact skills and richer human demonstrations could further expand humanoid mobility.

## Acknowledgments

We thank Qianshi Wang for assistance with the real-world experiments, and gratefully acknowledge AgiBot and DEEP Robotics for providing hardware support. This work was supported in part by the “Leading Goose” R&D Program of Zhejiang under Grant 2023C01177, the National Key R&D Program of China under Grant 2022YFB4701502, and the 2035 Key Technological Innovation Program of Ningbo City under Grant 2024Z300.

## References

[1] I. Radosavovic, S. Kamat, T. Darrell, and J. Malik. Learning humanoid locomotion over challenging terrain. arXiv preprint arXiv:2410.03654, 2024.
[2] K. Bonnen, J. S. Matthis, A. Gibaldi, M. S. Banks, D. M. Levi, and M. Hayhoe. Binocular vision and the control of foot placement during walking in natural terrain. Scientific reports, 11(1):20881, 2021.
[3] Z. Zhuang, S. Yao, and H. Zhao. Humanoid parkour learning. In Conference on Robot Learning (CoRL), 2024.
[4] S. Zhu, Z. Zhuang, M. Zhao, K.-Y. Lee, and H. Zhao. Hiking in the wild: A scalable perceptive parkour framework for humanoids. arXiv preprint arXiv:2601.07718, 2026.
[5] W. Sun, Y. Su, L. Huang, A. Zhang, D. Wei, M. San, D. Tian, E. Cao, F. Yan, E. Xie, et al. Now you see that: Learning end-to-end humanoid locomotion from raw pixels. arXiv preprint arXiv:2602.06382, 2026.
[6] J. Sun, G. Han, P. Sun, W. Zhao, J. Cao, J. Wang, Y. Guo, and Q. Zhang. Dpl: Depthonly perceptive humanoid locomotion via realistic depth synthesis and cross-attention terrain reconstruction. arXiv preprint arXiv:2510.07152, 2025.
[7] B. Nie, Y. Zhang, R. Jin, Z. Cao, H. Lin, X. Yang, and Y. Gao. Coordinated humanoid robot locomotion with symmetry equivariant reinforcement learning policy. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 40, pages 18523–18531, 2026.
[8] M. Mittal, N. Rudin, V. Klemm, A. Allshire, and M. Hutter. Symmetry considerations for learning task symmetric robot policies. In 2024 IEEE International Conference on Robotics and Automation (ICRA), pages 7433–7439. IEEE, 2024.
[9] Z. Su, X. Huang, D. Ordonez-Apraez, Y. Li, Z. Li, Q. Liao, G. Turrisi, M. Pontil, C. Semini, ˜ Y. Wu, et al. Leveraging symmetry in rl-based legged locomotion control. In 2024 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), pages 6899–6906. IEEE, 2024.
[10] X. B. Peng, Z. Ma, P. Abbeel, S. Levine, and A. Kanazawa. Amp: Adversarial motion priors for stylized physics-based character control. ACM Transactions on Graphics (ToG), 40(4): 1–20, 2021.
[11] A. Tang, T. Hiraoka, N. Hiraoka, F. Shi, K. Kawaharazuka, K. Kojima, K. Okada, and M. Inaba. Humanmimic: Learning natural locomotion and transitions for humanoid robot via wasserstein adversarial imitation. In 2024 IEEE International Conference on Robotics and Automation (ICRA), pages 13107–13114. IEEE, 2024.
[12] Q. Zhang, P. Cui, D. Yan, J. Sun, Y. Duan, G. Han, W. Zhao, W. Zhang, Y. Guo, A. Zhang, et al. Whole-body humanoid robot locomotion with human reference. In 2024 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), pages 11225–11231. IEEE, 2024.
[13] X. Cheng, K. Shi, A. Agarwal, and D. Pathak. Extreme parkour with legged robots. In 2024 IEEE International Conference on Robotics and Automation (ICRA), pages 11443–11450. IEEE, 2024.
[14] C. Zhang, W. Xiao, T. He, and G. Shi. Wococo: Learning whole-body humanoid control with sequential contacts. In Conference on Robot Learning (CoRL), 2024.
[15] E. Vollenweider, M. Bjelonic, V. Klemm, N. Rudin, J. Lee, and M. Hutter. Advanced skills through multiple adversarial motion priors in reinforcement learning. In 2023 IEEE International Conference on Robotics and Automation (ICRA), pages 5120–5126. IEEE, 2023.
[16] H. Wang, Z. Wang, J. Ren, Q. Ben, T. Huang, W. Zhang, and J. Pang. Beamdojo: Learning agile humanoid locomotion on sparse footholds. In Robotics: Science and Systems (RSS), 2025.
[17] Z. Wu, X. Huang, L. Yang, Y. Zhang, K. Sreenath, X. Chen, P. Abbeel, R. Duan, A. Kanazawa, C. Sferrazza, et al. Perceptive humanoid parkour: Chaining dynamic human skills via motion matching. arXiv preprint arXiv:2602.15827, 2026.
[18] J. Long, J. Ren, M. Shi, Z. Wang, T. Huang, P. Luo, and J. Pang. Learning humanoid locomotion with perceptive internal model. In 2025 IEEE International Conference on Robotics and Automation (ICRA), pages 9997–10003. IEEE, 2025.
[19] X. Cui, L. Feng, Y. Zhou, H. Han, Z. Liu, and H. Wang. Pilot: A perceptive integrated low-level controller for loco-manipulation over unstructured scenes. arXiv preprint arXiv:2601.17440, 2026.
[20] S. Ma, H. Chen, Z. Xu, Y. Zhao, K. Wu, R. Yang, L. Zou, Z. Gan, and W. Ding. Cmoe: Contrastive mixture of experts for motion control and terrain adaptation of humanoid robots. arXiv preprint arXiv:2603.03067, 2026.
[21] J. He, C. Zhang, F. Jenelten, R. Grandia, M. Bacher, and M. Hutter. Attention-based map ¨ encoding for learning generalized legged locomotion. Science Robotics, 10(105):eadv3604, 2025.
[22] D. Wang, X. Wang, X. Liu, J. Shi, Y. Zhao, C. Bai, and X. Li. More: Mixture of residual experts for humanoid lifelike gaits learning on complex terrains. arXiv preprint arXiv:2506.08840, 2025.
[23] Z. Zhuang, S. Zhu, M. Zhao, and H. Zhao. Deep whole-body parkour. arXiv preprint arXiv:2601.07701, 2026.
[24] Q. Zhang, G. Han, J. Sun, W. Zhao, C. Sun, J. Cao, J. Wang, Y. Guo, and R. Xu. Distillationppo: A novel two-stage reinforcement learning framework for humanoid robot perceptive locomotion. In 2025 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), pages 2916–2922. IEEE, 2025.
[25] Y. Liu, T. Yu, H. Song, H. Zhu, N. Hu, Y. Hao, X. Yao, X. Zang, H. Chen, and J. Zhao. Faststair: Learning to run up stairs with humanoid robots. arXiv preprint arXiv:2601.10365, 2026.
[26] N. Rudin, J. He, J. Aurand, and M. Hutter. Parkour in the wild: Learning a general and extensible agile locomotion policy using multi-expert distillation and rl fine-tuning. arXiv preprint arXiv:2505.11164, 2025.
[27] C. Mastalli, I. Havoutis, M. Focchi, D. G. Caldwell, and C. Semini. Motion planning for quadrupedal locomotion: Coupled planning, terrain mapping, and whole-body control. IEEE Transactions on Robotics, 36(6):1635–1648, 2020.
[28] A. Agrawal, S. Chen, A. Rai, and K. Sreenath. Vision-aided dynamic quadrupedal locomotion on discrete terrain using motion libraries. In 2022 International Conference on Robotics and Automation (ICRA), pages 4708–4714. IEEE, 2022.
[29] S. Fahmi, V. Barasuol, D. Esteban, O. Villarreal, and C. Semini. Vital: Vision-based terrain-aware locomotion for legged robots. IEEE Transactions on Robotics, 39(2):885–904, 2022.
[30] V. Tsounis, M. Alge, J. Lee, F. Farshidian, and M. Hutter. Deepgait: Planning and control of quadrupedal gaits using deep reinforcement learning. IEEE Robotics and Automation Letters, 5(2):3699–3706, 2020.
[31] F. Jenelten, J. He, F. Farshidian, and M. Hutter. Dtc: Deep tracking control. Science Robotics, 9(86):eadh5401, 2024.
[32] W. Yu, D. Jain, A. Escontrela, A. Iscen, P. Xu, E. Coumans, S. Ha, J. Tan, and T. Zhang. Visual-locomotion: Learning to walk on complex terrains with vision. In Conference on Robot Learning (CoRL), 2021.
[33] S. Gangapurwala, M. Geisert, R. Orsolino, M. Fallon, and I. Havoutis. Rloc: Terrain-aware legged locomotion using reinforcement learning and optimal control. IEEE Transactions on Robotics, 38(5):2908–2927, 2022.
[34] Z. Zhuang, Z. Fu, J. Wang, C. Atkeson, S. Schwertfeger, C. Finn, and H. Zhao. Robot parkour learning. In Conference on Robot Learning (CoRL), 2023.
[35] R. S. Sutton. Temporal credit assignment in reinforcement learning. University of Massachusetts Amherst, 1984.
[36] D. Zhu, C. Zhu, Z. Zhang, S. Xin, and Y. Liu. Learning safe locomotion for quadrupedal robots by derived-action optimization. In 2024 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), pages 6870–6876. IEEE, 2024.
[37] C. Zhang, N. Rudin, D. Hoeller, and M. Hutter. Learning agile locomotion on risky terrains. In 2024 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), pages 11864–11871. IEEE, 2024.
[38] F. Abdolhosseini, H. Y. Ling, Z. Xie, X. B. Peng, and M. Van de Panne. On learning symmetric locomotion. In Proceedings of the 12th ACM SIGGRAPH Conference on Motion, Interaction and Games, pages 1–10, 2019.
[39] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov. Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347, 2017.
[40] I. M. A. Nahrendra, B. Yu, and H. Myung. Dreamwaq: Learning robust quadrupedal locomotion with implicit terrain imagination via deep reinforcement learning. In 2023 IEEE International Conference on Robotics and Automation (ICRA), pages 5078–5084. IEEE, 2023.
[41] R. Huang, S. Zhu, Y. Du, and H. Zhao. Moe-loco: Mixture of experts for multitask locomotion. In 2025 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), pages 14218–14225. IEEE, 2025.
[42] R. A. Jacobs, M. I. Jordan, S. J. Nowlan, and G. E. Hinton. Adaptive mixtures of local experts. Neural computation, 3(1):79–87, 1991.
[43] S. Luo, S. Li, R. Yu, Z. Wang, J. Wu, and Q. Zhu. Pie: Parkour with implicit-explicit learning framework for legged robots. IEEE Robotics and Automation Letters, 9(11):9986–9993, 2024.
[44] P. Li, H. Li, Y. Ma, L. Chang, X. Yang, R. Yu, Y. Zhang, Y. Cao, Q. Zhu, and G. Sartoretti. Kivi: Kinesthetic-visuospatial integration for dynamic and safe egocentric legged locomotion. arXiv preprint arXiv:2509.23650, 2025.
[45] R. Yu, Q. Wang, H. Li, Z. Jun, Z. Wang, J. Wu, and Q. Zhu. Start: Traversing sparse footholds with terrain reconstruction. IEEE Robotics and Automation Letters, 11(2):2194–2201, 2025.
[46] F. Zargarbashi, J. Cheng, D. Kang, R. Sumner, and S. Coros. Robotkeyframing: Learning locomotion with high-level objectives via mixture of dense and sparse rewards. In Conference on Robot Learning (CoRL), 2024.
[47] T. Huang, J. Ren, H. Wang, Z. Wang, Q. Ben, M. Wen, X. Chen, J. Li, and J. Pang. Learning humanoid standing-up control across diverse postures. In Robotics: Science and Systems (RSS), 2025.
[48] G. Cesa, L. Lang, and M. Weiler. A program to build e(n)-equivariant steerable cnns. In International Conference on Learning Representations (ICLR), 2022.
[49] V. Makoviychuk, L. Wawrzyniak, Y. Guo, M. Lu, K. Storey, M. Macklin, D. Hoeller, N. Rudin, A. Allshire, A. Handa, et al. Isaac gym: High performance gpu-based physics simulation for robot learning. arXiv preprint arXiv:2108.10470, 2021.
[50] M. Macklin. Warp: A high-performance python framework for gpu simulation and graphics. In NVIDIA GPU Technology Conference (GTC), volume 3, 2022.
[51] Z. Fu, A. Kumar, J. Malik, and D. Pathak. Minimizing energy consumption leads to the emergence of gaits in legged robots. In Conference on Robot Learning (CoRL), 2021.
[52] B. R. Whittington and D. G. Thelen. A simple mass-spring model with roller feet can induce the ground reactions observed in human walking. Journal of biomechanical engineering, 131 (1):011013, 2009.
[53] N. Rudin, D. Hoeller, P. Reist, and M. Hutter. Learning to walk in minutes using massively parallel deep reinforcement learning. In Conference on Robot Learning (CoRL), 2021.
[54] N. Mahmood, N. Ghorbani, N. F. Troje, G. Pons-Moll, and M. J. Black. Amass: Archive of motion capture as surface shapes. In Proceedings of the IEEE/CVF international conference on computer vision, pages 5442–5451, 2019.
[55] W. Xie, J. Han, J. Zheng, H. Li, X. Liu, J. Shi, W. Zhang, C. Bai, and X. Li. Kungfubot: Physics-based humanoid whole-body control for learning highly-dynamic skills. In D. Belgrave, C. Zhang, H. Lin, R. Pascanu, P. Koniusz, M. Ghassemi, and N. Chen, editors, Advances in Neural Information Processing Systems, volume 38, pages 62406–62433. Curran Associates, Inc., 2025. URL [https://proceedings.neurips.cc/paper\_files/paper/2025/file/5a0e51901cff2b42d379ec7869603e91-Paper-Conference.pdf](https://proceedings.neurips.cc/paper_files/paper/2025/file/5a0e51901cff2b42d379ec7869603e91-Paper-Conference.pdf).

## A Policy Training Details

## A.1 Terrain Curriculum

As shown in Fig. 10, we generate five types of terrain for policy learning. Each terrain type contains 20 difficulty levels, with the difficulty progressively increased according to the curriculum strategy in [53]. Each terrain instance is constructed over a rectangular region measuring $8\mathrm{m}\times 4\mathrm{m}$

![](images/page_13_image_3.webp)

<details>
<summary>natural_image</summary>

Overview of the five terrain types: slope, stairs, discrete terrain, gap, and platform.
</details>

Figure 10: Overview of terrain types used for training.

<table><tr><td>Terrain Type</td><td>Parameter</td><td>Range</td></tr><tr><td>Slope</td><td>Incline</td><td>[0, 20]°</td></tr><tr><td rowspan="2">Stairs</td><td>Step length</td><td>[0.25, 0.4] m</td></tr><tr><td>Step height</td><td>[0.05, 0.2] m</td></tr><tr><td>Discrete</td><td>Obstacle height</td><td>[0.05, 0.2] m</td></tr><tr><td rowspan="2">Gap</td><td>Width</td><td>[0.1, 0.8] m</td></tr><tr><td>Depth</td><td>[0.3, 0.6] m</td></tr><tr><td>Platform</td><td>Height</td><td>[0.05, 0.4] m</td></tr></table>

Table 3: Parameter ranges in the terrain curriculum.

## A.2 Commands

At timestep t, the locomotion command is defined as $\mathbf{u}_t = [v_x^{\mathrm{cmd}}, v_y^{\mathrm{cmd}}, \omega_z^{\mathrm{cmd}}]^{\top}$ . During training, the robot is commanded to traverse the terrain along a straight path aligned with the x-axis of the world frame while tracking a target heading. The yaw angular velocity command $\omega_{z}^{\mathrm{cmd}}$ is computed from the heading error, while the translational commands $v_{x}^{\mathrm{cmd}}$ and $v_{y}^{\mathrm{cmd}}$ are obtained by projecting the prescribed forward velocity from the world frame into the base frame. The terrain-specific ranges of the forward velocity and target heading are summarized in Table 4.

| Terrain Type | Forward Velocity (m/s) | Heading (°) |
| --- | --- | --- |
| Slope | $\mathcal{U}(-1,1)$ | $\mathcal{U}(-80,80)$ |
| Stairs, discrete | $\mathcal{U}(0,1.2)$ | $\mathcal{U}(-30,30)$ |
| Gap, platform | $\mathcal{U}(0,1.2)$ | $\mathcal{U}(-15,15)$ |

Table 4: Ranges of the forward velocity and target heading.

To encourage omnidirectional locomotion, we further uniformly sample $u_{t}$ in the base frame from a predefined command space after the robot has cleared the highest terrain difficulty and exited the terrain region. This stage exposes the policy to diverse combinations of forward, lateral, and turning motions beyond structured terrain-traversal commands. The corresponding command ranges are listed in Table 5.

| Command Term | Range |
| --- | --- |
| Forward velocity | $\mathcal{U}(-1, 1)$ m/s |
| Lateral velocity | $\mathcal{U}(-0.4, 0.4)$ m/s |
| Yaw angular velocity | $\mathcal{U}(-1.2, 1.2)$ rad/s |

Table 5: Ranges of the locomotion commands.

## A.3 Rewards

Table 6 summarizes the reward terms used for policy learning, grouped by reward category. For each term, the table provides its mathematical expression and coefficient. It also reports the advantage weight associated with each reward group in the multi-critic formulation. Table 7 defines the main symbols used in these reward expressions.

| Term | Expression | Weight |
| --- | --- | --- |
| (a) Locomotion Reward | $r^l$ | $w_l = 1.0$ |
| Linear Velocity Tracking | $\exp\left(-\\\|\mathbf{v}_{xy}-\mathbf{v}_{xy}^{\text{cmd}}\\\|_{2}^{2}/\sigma_v\right)$ | 1.0 |
| Angular Velocity Tracking | $\exp\left(-(\boldsymbol{\omega}_{\text{yaw}}-\boldsymbol{\omega}_{\text{yaw}}^{\text{cmd}})^2/\sigma_\omega\right)$ | 0.8 |
| Orientation | $\exp\left(-\\\|\mathbf{g}_{xy}\\\|^2/\sigma_g\right)$ | 0.5 |
| Angular Velocity (xy) | $\exp\left(-\\\|\boldsymbol{\omega}_{xy}\\\|_2^2/\sigma_\omega\right)$ | 0.25 |
| Base Height | $\exp\left(-(h_b-h_b^{\text{tar}})^2/\sigma_h\right)$ | 0.4 |
| Action Rate | $\frac{1}{N}\\\|\mathbf{a}_t-\mathbf{a}_{t-1}\\\|^2$ | -0.12 |
| Smoothness | $\frac{1}{N}\\\|\mathbf{a}_t-2\mathbf{a}_{t-1}+\mathbf{a}_{t-2}\\\|^2$ | -0.06 |
| DoF Velocity | $\frac{1}{N}\\\|\dot{\boldsymbol{\theta}}/\dot{\boldsymbol{\theta}}^{\text{max}}\\\|_2^2$ | -0.96 |
| DoF Torque | $\frac{1}{N}\\\|\boldsymbol{\tau}/\boldsymbol{\tau}^{\text{max}}\\\|_2^2$ | -0.6 |
| DoF Deviation | $\frac{1}{N}\\\|\boldsymbol{\theta}-\boldsymbol{\theta}^{\text{def}}\\\|_1$ | -1.8 |
| DoF Position Limits | $\frac{1}{N}\\\|\mathbb{1}(\boldsymbol{\theta} \notin [\boldsymbol{\theta}^{\text{min}}, \boldsymbol{\theta}^{\text{max}}])\\\|_1$ | -1.5 |
| DoF Velocity Limits | $\frac{1}{N}\\\|\mathbb{1}(\|\dot{\boldsymbol{\theta}}\| > \dot{\boldsymbol{\theta}}^{\text{max}})\\\|_1$ | -6.0 |
| DoF Torque Limits | $\frac{1}{N}\\\|\mathbb{1}(\|\boldsymbol{\tau}\| > \boldsymbol{\tau}^{\text{max}})\\\|_1$ | -6.0 |
| Stand Still | $\frac{1}{N}\\\|\boldsymbol{\theta}-\boldsymbol{\theta}^{\text{def}}\\\|_1 \cdot \mathbb{1}(\\\|\mathbf{u}_t\\\|_2 \leq \epsilon)$ | -0.12 |
| Single Support | $\mathbb{1}[\\\|\mathbf{u}_t\\\|_2 \leq \epsilon \lor \exists t' \in [t-0.2\,s, t] \text{s.t. } n_{t'}^{\text{con}} = 1]$ | 0.2 |
| Impact Velocity | $\sum_{i=1}^{2} v_{z,i}^{\text{f}^2} \cdot c_i$ | -1.3 |
| Contact Slippage | $\sum_{i=1}^{2} \\\|\mathbf{v}_{xy,i}^{\text{f}}\\\|_2^2 \cdot c_i$ | -0.2 |
| Feet Air Time | $\sum_{i=1}^{2} \max(t_{\text{air},i}-t_{\text{air}}^{\text{tar}}, 0) \cdot c_i^{\text{first}}$ | -2.0 |
| Feet Stumble | $\sum_{i=1}^{2} \mathbb{1}(\\\|\mathbf{F}_{xy,i}^{\text{f}}\\\|_2 > 3\|F_{z,i}^{\text{f}}\|)$ | -2.0 |
| Feet Lateral Distance | $\exp\left(\min(d_y-d_y^{\text{min}}, 0)/\sigma_d\right)$ | 0.08 |
| (b) Foothold Reward | $r^f$ | $w_f = 0.25$ |
| Imagined Foothold Guidance1 | $\exp\left(-(\sum_{i=1}^{2} \tilde{\rho}_{i,t})^2/\sigma_f\right)$ | 1.0 |
| (c) Style Reward | $r^s$ | $w_s = 0.2$ |
| AMP | $\max[0, 1 - 0.25(D_i(\psi_t)-1)^2]$ | 1.0 |

1 On continuous slopes, we set $\tilde{\rho}_{i,t} = 0$ for both feet $(r_{t}^{f}=1)$ since the patch-maximum sole-height estimate can misinterpret valid slope-induced height variation as missing support; the metric is intended for locally near-horizontal regions.

Table 6: Reward terms and weights.

| Symbol | Description |
| --- | --- |
| $\sigma_v, \sigma_\omega, \sigma_g, \sigma_h, \sigma_d, \sigma_f$ | Gaussian variance scales, set to 0.25, 0.25, 0.01, 0.01, 0.03, and 0.0625. |
| $\boldsymbol{\theta}^{\min}, \boldsymbol{\theta}^{\max}$ | Lower and upper joint position limits. |
| $\boldsymbol{\theta}^{\text{def}}$ | Default joint positions. |
| $\dot{\boldsymbol{\theta}}^{\max}$ | Maximum allowable joint velocities. |
| $\boldsymbol{\tau}$ | Computed joint torques. |
| $\boldsymbol{\tau}^{\max}$ | Maximum allowable joint torques. |
| $\epsilon$ | Threshold for identifying zero-command, set to 0.15. |
| $h_b, h_b^{\text{tar}}$ | Base height and target base height relative to the ground. $h_b^{\text{tar}} = 0.68$. |
| $t_{\text{air},i}, t_{\text{air}}^{\text{tar}}$ | Air time of foot i and target air time. $t_{\text{air}}^{\text{tar}} = 0.4$. |
| $c_i^{\text{first}}$ | Binary indicator of whether foot i makes its first contact with the ground. |
| $n_{t'}^{\text{con}}$ | Number of feet in contact with the ground at time $t'$. |
| $\mathbf{F}_i^f$ | Contact force on foot i. |
| $\mathbf{v}_i^f$ | Velocity of foot i. |
| $d_y$ | Lateral distance between the two feet. |
| $d_y^{\min}$ | Minimum allowable lateral distance between two feet, set to 0.22. |

Table 7: Symbols in the reward definitions.

## A.4 Network Architectures

Table 8 summarizes the network architectures used in our framework.

<table><tr><td>Module</td><td>Submodule</td><td>Component</td><td>Structure</td></tr><tr><td rowspan="7">Asymmetric Actor-Critic</td><td rowspan="4">MoE Actor</td><td>Number of experts</td><td>5</td></tr><tr><td>Expert MLP hidden size</td><td>[1024, 512, 128]</td></tr><tr><td>Gate MLP hidden size</td><td>128</td></tr><tr><td>Activation</td><td>ELU</td></tr><tr><td rowspan="3">Multi-Critic</td><td>Number of critics</td><td>3</td></tr><tr><td>MLP size</td><td>[512, 256, 128]</td></tr><tr><td>Activation</td><td>ELU</td></tr><tr><td rowspan="14">Encoder</td><td rowspan="3">Proprioception Encoder</td><td>MLP hidden size</td><td>[512, 256, 128]</td></tr><tr><td>Activation</td><td>ELU</td></tr><tr><td>MLP embedding dim</td><td>128</td></tr><tr><td rowspan="5">Depth Encoder</td><td>CNN Channels</td><td>[32, 64, 128]</td></tr><tr><td>CNN kernel sizes</td><td>[8, 4, 3]</td></tr><tr><td>CNN strides</td><td>[4, 2, 2]</td></tr><tr><td>Activation</td><td>ELU</td></tr><tr><td>CNN embedding dim</td><td>128</td></tr><tr><td rowspan="2">Temporal Encoder</td><td>GRU hidden dim</td><td>256</td></tr><tr><td>GRU layers</td><td>1</td></tr><tr><td rowspan="3">Fusion Encoder</td><td>MLP hidden size</td><td>[512, 256, 128]</td></tr><tr><td>Activation</td><td>ELU</td></tr><tr><td>MLP embedding dim</td><td>48</td></tr><tr><td>Latent Linear Heads</td><td>Output dims</td><td> $\hat{\mathbf{z}}_t^f : 16, \hat{\mathbf{z}}_t^b : 16, \hat{\mathbf{z}}_t^p : 16$ </td></tr><tr><td rowspan="3" colspan="2">Estimator</td><td>MLP hidden size</td><td>[512, 256, 128]</td></tr><tr><td>Activation</td><td>ELU</td></tr><tr><td>Output dims</td><td> $\hat{\mathbf{v}}_t : 3$ </td></tr><tr><td rowspan="2" colspan="2">Foothold Imagination Model</td><td>MLP hidden size</td><td>[256, 128]</td></tr><tr><td>Activation</td><td>ELU</td></tr><tr><td rowspan="3" colspan="2">Multi-Discriminator</td><td>Number of discriminators</td><td>5</td></tr><tr><td>MLP hidden size</td><td>[512, 256, 128]</td></tr><tr><td>Activation</td><td>ReLU</td></tr></table>

Table 8: Network architectures.

## A.5 Training Hyperparameters

Table 9 summarizes the main hyperparameters used to train the components of our framework. We use four separate Adam optimizers for PPO, the encoder and estimator, the foothold imagination model, and the multi-discriminator, all initialized with a learning rate of $5\times10^{-4}$

<table><tr><td>Component</td><td>Parameter</td><td>Value</td></tr><tr><td rowspan="10">PPO</td><td>Value loss coef</td><td>1.0</td></tr><tr><td>Entropy coef</td><td>0.005</td></tr><tr><td>Desired KL</td><td>0.01</td></tr><tr><td>Minimum policy std</td><td>0.2</td></tr><tr><td>GAE λ</td><td>0.95</td></tr><tr><td>Reward discount γ</td><td>0.99</td></tr><tr><td>Number of environments</td><td>4096</td></tr><tr><td>Num steps per iteration</td><td>24</td></tr><tr><td>Num learning epochs</td><td>5</td></tr><tr><td>Num mini-batches</td><td>4</td></tr><tr><td rowspan="4">Encoder</td><td>Base height map MSE coef</td><td>2.0</td></tr><tr><td>Foot height maps MSE coef</td><td>1.0</td></tr><tr><td>Next proprioception MSE coef</td><td>5.0</td></tr><tr><td>VAE KL divergence coef</td><td>1.0</td></tr><tr><td>Estimator</td><td>Velocity MSE coef</td><td>2.0</td></tr><tr><td rowspan="2">Multi-Discriminator</td><td>Weight decay</td><td> $1 \times 10^{-4}$ </td></tr><tr><td>Gradient penalty coef  $w^{gp}$ </td><td>20.0</td></tr></table>

Table 9: Training hyperparameters.

## A.6 Domain Randomization

Table 10 summarizes the domain randomization settings used in our framework, including those applied to the system dynamics and depth sensing.

<table><tr><td>Category</td><td>Parameter</td><td>Range / Value</td></tr><tr><td rowspan="10">Dynamics</td><td>Base added mass</td><td> $\mathcal{U}(-2.0, 12.5)$  kg</td></tr><tr><td>Base CoM offset</td><td> $\mathcal{U}(-0.1, 0.1)$  m</td></tr><tr><td>Link mass</td><td> $\mathcal{U}(0.9, 1.1) \times \text{default}$ </td></tr><tr><td>Link CoM offset</td><td> $\mathcal{U}(-0.01, 0.01)$  m</td></tr><tr><td>Motor strength</td><td> $\mathcal{U}(0.8, 1.2) \times \text{default}$ </td></tr><tr><td>PD gains</td><td> $\mathcal{U}(0.9, 1.1) \times \text{default}$ </td></tr><tr><td>Ground friction</td><td> $\mathcal{U}(0.2, 1.25)$ </td></tr><tr><td>Action delay</td><td> $\mathcal{U}(0, 2)$  control steps</td></tr><tr><td>Push interval</td><td>12 s</td></tr><tr><td>Push velocity</td><td> $\mathcal{U}(-0.4, 0.4)$  m/s</td></tr><tr><td rowspan="5">Depth Sensing</td><td>Camera position offset</td><td> $\mathcal{U}(-0.01, 0.01)$  m</td></tr><tr><td>Camera orientation offset</td><td> $\mathcal{U}(-1, 1)^{\circ}$ </td></tr><tr><td>Horizontal FoV offset</td><td> $\mathcal{U}(-1, 1)^{\circ}$ </td></tr><tr><td>Vertical FoV offset</td><td> $\mathcal{U}(-1, 1)^{\circ}$ </td></tr><tr><td>Self-occluded pixel noise</td><td> $\mathcal{N}(0, (0.1\mathrm{m})^{2})$ </td></tr></table>

Table 10: Domain randomization settings.

## A.7 Termination Criteria

An episode is terminated when any of the following conditions is satisfied:

• The episode reaches its maximum duration.
• The robot moves outside the terrain boundary.
• The contact force on any termination-contact link exceeds a predefined threshold.
• The robot exhibits severe orientation instability.
• On gap terrain, any foot drops below a predefined threshold beneath the ground plane.

## A.8 Motion Prior Dataset

For each terrain type, the corresponding motion priors are sourced from two datasets: customized motion recordings collected using a motion capture system and a selected subset of the open-source AMASS dataset [54]. Across all terrain families, the source data contain 71 unique clips totaling 521 s, with cross-terrain reuse. All motion sequences are automatically retargeted to our humanoid following Xie et al. [55]. Table 11 summarizes the statistics of the motion datasets used for training.

<table><tr><td rowspan="2">Terrain Type</td><td colspan="3">Flat-ground motions</td><td colspan="5">Terrain traversals</td><td rowspan="2">Total Time (s)</td></tr><tr><td>Forward</td><td>Backward</td><td>Turn</td><td>Slope</td><td>Stairs</td><td>Step</td><td>Gap</td><td>Platform</td></tr><tr><td>Slope</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td></td><td></td><td></td><td></td><td>261.3</td></tr><tr><td>Stairs</td><td>✓</td><td></td><td>✓</td><td></td><td>✓</td><td></td><td></td><td></td><td>295.8</td></tr><tr><td>Discrete</td><td>✓</td><td></td><td>✓</td><td></td><td></td><td>✓</td><td></td><td></td><td>136.0</td></tr><tr><td>Gap</td><td>✓</td><td></td><td>✓</td><td></td><td></td><td></td><td>✓</td><td></td><td>174.5</td></tr><tr><td>Platform</td><td>✓</td><td></td><td>✓</td><td></td><td></td><td>✓</td><td></td><td>✓</td><td>181.6</td></tr></table>

Table 11: Motion dataset statistics.

## B Equivariant Network Details

## B.1 Mirror Transformations and Symmetry-Structured Encoder Inputs

This section formalizes the mirror transformations and symmetry operators used in our method. We first define the mirror transformations used for data augmentation in Sec. 3.3. We then describe the structure of the encoder inputs and introduce the associated operators for constructing symmetry-structured representations, which are also used in the proofs in Appendix B.2.

We begin with the mirror transformation $\mathcal{M}_c$ for the latent representation $\hat{\mathbf{z}}_t$ defined as an exchange between the left and right channel groups. More generally, $\mathcal{M}_c$ is the primitive mirror operator for symmetry-structured vectors. For a vector whose channel dimension is partitioned into two paired groups, $\mathcal{M}_c$ swaps the two groups:

$$
\mathbf {X} = [ \mathbf {X} ^ {(L)}, \mathbf {X} ^ {(R)} ] ^ {\top} \quad \mathcal {M} _ {c} \mathbf {X} = [ \mathbf {X} ^ {(R)}, \mathbf {X} ^ {(L)} ] ^ {\top}. \tag {5}
$$

We next define the mirror transformation $\mathcal{M}_p$ for proprioception. To specify its action on joint-space variables, we introduce the following block notation. For any joint-space quantity, including joint positions, joint velocities, and actions, we write $\mathbf{x} = \left[\mathbf{x}_R^{\text{leg}}, \mathbf{x}_L^{\text{leg}}, x^{\text{waist}}, \mathbf{x}_R^{\text{arm}}, \mathbf{x}_L^{\text{arm}}\right]^{\top} \in \mathbb{R}^{21}$ . Each leg block is ordered as (hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll), and each arm block is ordered as (shoulder pitch, shoulder roll, shoulder yaw, elbow).

Under reflection about the sagittal plane, the left and right kinematic chains are exchanged, and the sign of each coordinate depends on the corresponding physical axis convention. We therefore define the sign vectors for the joint blocks as $\boldsymbol{s}_{\mathrm{leg}} = [1, -1, -1, 1, 1, -1]^{\top}$ and $\boldsymbol{s}_{\mathrm{arm}} = [1, -1, -1, 1]^{\top}$. The resulting joint-block reflection is defined as

$$
\mathcal {F} (\mathbf {x}) = \left[ \mathbf {x} _ {L} ^ {\text {leg}} \odot \boldsymbol {s} _ {\text {leg}}, \mathbf {x} _ {R} ^ {\text {leg}} \odot \boldsymbol {s} _ {\text {leg}}, - x ^ {\text {waist}}, \mathbf {x} _ {L} ^ {\text {arm}} \odot \boldsymbol {s} _ {\text {arm}}, \mathbf {x} _ {R} ^ {\text {arm}} \odot \boldsymbol {s} _ {\text {arm}} \right] ^ {\top}, \tag {6}
$$

where ⊙ denotes element-wise multiplication. For the remaining proprioceptive quantities with explicit physical semantics, namely base-frame polar vectors, base angular velocities, and velocity commands, we use the sign vectors $\boldsymbol{s}_{y} = [1, -1, 1]^{\top}, \boldsymbol{s}_{\omega} = [-1, 1, -1]^{\top}$ , and $\boldsymbol{s}_{u} = [1, -1, -1]^{\top}$

Table 12 summarizes the mirror transformations used for data augmentation in Sec. 3.3, including those for proprioception, actor observations, privileged states, and actions.

<table><tr><td>Transformation</td><td>Component</td><td>Variable</td><td>Mirror rule</td><td>Dim.</td></tr><tr><td rowspan="7"> $\mathcal{M}_{p}$ </td><td colspan="4">Proprioception  $\mathbf{o}_{t}^{p}$ </td></tr><tr><td>Base angular velocity</td><td> $\boldsymbol{\omega}_{t}$ </td><td> $\boldsymbol{\omega}_{t} \odot \boldsymbol{s}_{\omega}$ </td><td>3</td></tr><tr><td>Projected gravity</td><td> $\mathbf{g}_{t}$ </td><td> $\mathbf{g}_{t} \odot \boldsymbol{s}_{y}$ </td><td>3</td></tr><tr><td>Velocity command</td><td> $\mathbf{u}_{t}$ </td><td> $\mathbf{u}_{t} \odot \boldsymbol{s}_{u}$ </td><td>3</td></tr><tr><td>Joint positions</td><td> $\boldsymbol{\theta}_{t}$ </td><td> $\mathcal{F}(\boldsymbol{\theta}_{t})$ </td><td>21</td></tr><tr><td>Joint velocities</td><td> $\dot{\boldsymbol{\theta}}_{t}$ </td><td> $\mathcal{F}(\dot{\boldsymbol{\theta}}_{t})$ </td><td>21</td></tr><tr><td>Previous action</td><td> $\mathbf{a}_{t-1}$ </td><td> $\mathcal{F}(\mathbf{a}_{t-1})$ </td><td>21</td></tr><tr><td rowspan="4"> $\mathcal{M}_{o}$ </td><td colspan="4">Actor observation  $\mathbf{o}_{t}^{a}$ </td></tr><tr><td>Proprioception</td><td> $\mathbf{o}_{t}^{p}$ </td><td> $\mathcal{M}_{p}\mathbf{o}_{t}^{p}$ </td><td>72</td></tr><tr><td>Base velocity estimate</td><td> $\hat{\mathbf{v}}_{t}$ </td><td> $\mathcal{M}_{v}\hat{\mathbf{v}}_{t} = \hat{\mathbf{v}}_{t} \odot \boldsymbol{s}_{y}$ </td><td>3</td></tr><tr><td>Encoder latent</td><td> $\hat{\mathbf{z}}_{t} = [\hat{\mathbf{z}}_{t}^{f}, \hat{\mathbf{z}}_{t}^{b}, \hat{\mathbf{z}}_{t}^{p}]^{\top}$ </td><td> $[\mathcal{M}_{c}\hat{\mathbf{z}}_{t}^{f}, \mathcal{M}_{c}\hat{\mathbf{z}}_{t}^{b}, \mathcal{M}_{c}\hat{\mathbf{z}}_{t}^{p}]^{\top}$ </td><td>48</td></tr><tr><td rowspan="9"> $\mathcal{M}_{s}$ </td><td colspan="4">Privileged state  $\mathbf{s}_{t}$ </td></tr><tr><td>Proprioception</td><td> $\mathbf{o}_{t}^{p}$ </td><td> $\mathcal{M}_{p}\mathbf{o}_{t}^{p}$ </td><td>72</td></tr><tr><td>Base linear velocity</td><td> $\mathbf{v}_{t}$ </td><td> $\mathcal{M}_{v}\mathbf{v}_{t} = \mathbf{v}_{t} \odot \boldsymbol{s}_{y}$ </td><td>3</td></tr><tr><td>Foot linear velocities</td><td> $[\mathbf{v}_{t,R}^{f}, \mathbf{v}_{t,L}^{f}]^{\top}$ </td><td> $[\mathbf{v}_{t,L}^{f} \odot \boldsymbol{s}_{y}, \mathbf{v}_{t,R}^{f} \odot \boldsymbol{s}_{y}]^{\top}$ </td><td>6</td></tr><tr><td>Foot contact</td><td> $[c_{t,R}, c_{t,L}]^{\top}$ </td><td> $[c_{t,L}, c_{t,R}]^{\top}$ </td><td>2</td></tr><tr><td>Hand positions</td><td> $[\mathbf{p}_{t,R}^{h}, \mathbf{p}_{t,L}^{h}]^{\top}$ </td><td> $[\mathbf{p}_{t,L}^{h} \odot \boldsymbol{s}_{y}, \mathbf{p}_{t,R}^{h} \odot \boldsymbol{s}_{y}]^{\top}$ </td><td>6</td></tr><tr><td>Foot positions</td><td> $[\mathbf{p}_{t,R}^{f}, \mathbf{p}_{t,L}^{f}]^{\top}$ </td><td> $[\mathbf{p}_{t,L}^{f} \odot \boldsymbol{s}_{y}, \mathbf{p}_{t,R}^{f} \odot \boldsymbol{s}_{y}]^{\top}$ </td><td>6</td></tr><tr><td>Base height map</td><td> $\mathbf{H}_{t}^{b}$ </td><td> $\mathcal{M}_{2D}\mathbf{H}_{t}^{b}$ </td><td> $18 \times 10$ </td></tr><tr><td>Foot height maps</td><td> $(\mathbf{H}_{t,R}^{f}, \mathbf{H}_{t,L}^{f})$ </td><td> $(\mathcal{M}_{2D}\mathbf{H}_{t,L}^{f}, \mathcal{M}_{2D}\mathbf{H}_{t,R}^{f})$ </td><td> $2 \times 10 \times 5$ </td></tr><tr><td rowspan="2"> $\mathcal{M}_{a}$ </td><td colspan="4">Action  $\mathbf{a}_{t}$ </td></tr><tr><td>Action</td><td> $\mathbf{a}_{t}$ </td><td> $\mathcal{F}(\mathbf{a}_{t})$ </td><td>21</td></tr></table>

Table 12: Component-wise mirror rules used in the data augmentation procedure for proprioceptions, latent representations, actor observations, privileged states, and actions.

Next, we analyze the structure of the encoder inputs and define the corresponding mirror operators used in the proofs in Appendix B.2. Because mirror equivariance is implemented through modules with explicitly paired left-right channels, their inputs must share the same symmetry-structured form. In our setting, this form is obtained by organizing the features into paired left and right channels. We describe this construction below for temporal proprioceptive and image inputs.

We first consider the temporal proprioception $\mathbf{o}_{t-h+1:t}^{p}$. This representation does not explicitly separate the left and right sides. We therefore introduce a fixed reorganization operator $\mathcal{T}$ that maps the length-h proprioceptive history into a symmetry-structured left-right representation:

$$
\bar {\mathbf {o}} _ {t} ^ {p} = \mathcal {T} \left(\mathbf {o} _ {t - h + 1: t} ^ {p}\right) = \left[ \bar {\mathbf {o}} _ {t, L} ^ {p}, \bar {\mathbf {o}} _ {t, R} ^ {p} \right] ^ {\top}, \quad \bar {\mathbf {o}} _ {t, L} ^ {p}, \bar {\mathbf {o}} _ {t, R} ^ {p} \in \mathbb {R} ^ {4 2 \times h}. \tag {7}
$$

Each branch is constructed by concatenating the corresponding per-frame slices over the past h time steps. The definitions of the per-frame slices $\bar{\mathbf{o}}_{t - k,L}^{p}$ and $\bar{\mathbf{o}}_{t - k,R}^{p}$ for $k\in \{0,\dots ,h - 1\}$ , are listed in Table 13. Under this reorganization, the mirror transformation reduces to simple branch exchange:

$$
\mathcal {M} _ {c} \bar {\mathbf {o}} _ {t} ^ {p} = [ \bar {\mathbf {o}} _ {t, R} ^ {p}, \bar {\mathbf {o}} _ {t, L} ^ {p} ] ^ {\top}. \tag {8}
$$

| Component | Left slice $\bar{\mathbf{o}}^{p}_{t-k,L}$ | Right slice $\bar{\mathbf{o}}^{p}_{t-k,R}$ | Dim. |
| --- | --- | --- | --- |
| Base angular velocity | $\boldsymbol{\omega}_{t-k}$ | $\boldsymbol{\omega}_{t-k} \odot \boldsymbol{s}_{\omega}$ | 3 |
| Projected gravity | $\mathbf{g}_{t-k}$ | $\mathbf{g}_{t-k} \odot \boldsymbol{s}_{y}$ | 3 |
| Velocity command | $\mathbf{u}_{t-k}$ | $\mathbf{u}_{t-k} \odot \boldsymbol{s}_{u}$ | 3 |
| Joint positions | $[\boldsymbol{\theta}_{t-k,L}^{\text{leg}}, \boldsymbol{\theta}_{t-k,L}^{\text{arm}}, \boldsymbol{\theta}_{t-k}^{\text{waist}}]^{\top}$ | $[\boldsymbol{\theta}_{t-k,R}^{\text{leg}} \odot \boldsymbol{s}_{\text{leg}}, \boldsymbol{\theta}_{t-k,R}^{\text{arm}} \odot \boldsymbol{s}_{\text{arm}}, -\boldsymbol{\theta}_{t-k}^{\text{waist}}]^{\top}$ | 11 |
| Joint velocities | $[\boldsymbol{\dot{\theta}}_{t-k,L}^{\text{leg}}, \dot{\boldsymbol{\theta}}_{t-k,L}^{\text{arm}}, \dot{\boldsymbol{\theta}}_{t-k}^{\text{waist}}]^{\top}$ | $[\dot{\boldsymbol{\theta}}_{t-k,R}^{\text{leg}} \odot \boldsymbol{s}_{\text{leg}}, \dot{\boldsymbol{\theta}}_{t-k,R}^{\text{arm}} \odot \boldsymbol{s}_{\text{arm}}, -\dot{\boldsymbol{\theta}}_{t-k}^{\text{waist}}]^{\top}$ | 11 |
| Previous action | $[\mathbf{a}_{t-k-1,L}^{\text{leg}}, \mathbf{a}_{t-k-1,L}^{\text{arm}}, a_{t-k-1}^{\text{waist}}]^{\top}$ | $[\mathbf{a}_{t-k-1,R}^{\text{leg}} \odot \boldsymbol{s}_{\text{leg}}, \mathbf{a}_{t-k-1,R}^{\text{arm}} \odot \boldsymbol{s}_{\text{arm}}, -a_{t-k-1}^{\text{waist}}]^{\top}$ | 11 |

Table 13: Per-frame left and right slices used by the reorganization operator $\mathcal{T}$.

We then consider the image input $\mathbf{I}_t$. Images naturally exhibit a left-right spatial structure. We therefore use the horizontal reflection operator $\mathcal{M}_{2\mathrm{D}}$ for two-dimensional vectors. For $\mathbf{Y}\in\mathbb{R}^{H\times W}$, including an image or any image-derived representation, $\mathcal{M}_{2\mathrm{D}}$ acts along the width dimension and performs a horizontal flip:

$$
\left[ \mathcal {M} _ {\mathrm{2D}} \mathbf {Y} \right] _ {i, j} = \mathbf {Y} _ {i, W + 1 - j}, \quad i = 1, \dots , H, j = 1, \dots , W. \tag {9}
$$

Although an image already has a left-right spatial structure, it does not directly provide paired left-right channels along the channel dimension. To address this issue, we introduce a lift convolution layer in the equivariant CNN (Appendix B.2), which lifts the input image to a symmetry-structured feature representation with explicitly paired left and right channels.

## B.2 Equivariance Proofs for Network Components

To construct an encoder that satisfies the desired equivariance property, we design each module as an equivariant network. These modules include equivariant MLPs, equivariant GRUs, and an equivariant CNN, which can in turn be decomposed into compositions of equivariant linear and convolutional layers. In this section, we first present the construction and properties of these equivariant network components and provide the corresponding proofs. We then use these results to establish the equivariance of each latent head in the encoder of Sec. 3.3.

**Equivariant Linear Layer** An equivariant linear layer has the same affine form as a standard linear layer, but its weight matrix and bias are constrained to follow a symmetry-preserving block structure. We define $f:\mathbb{R}^{2C_{\mathrm{in}}}\to \mathbb{R}^{2C_{\mathrm{out}}}$ as

$$
f (\mathbf {x}) = W \mathbf {x} + \mathbf {b}, \quad \mathbf {x} = \left[ \begin{array}{l} \mathbf {x} ^ {(1)} \\ \mathbf {x} ^ {(2)} \end{array} \right], \quad W = \left[ \begin{array}{c c} A & B \\ B & A \end{array} \right], \quad \mathbf {b} = \left[ \begin{array}{l} \mathbf {a} \\ \mathbf {a} \end{array} \right]. \tag {10}
$$

Here, $\mathbf{x}\in\mathbb{R}^{2C_{\mathrm{in}}}$ is the symmetry-structured input feature vector. $A$, $B\in\mathbb{R}^{C_{\mathrm{out}}\times C_{\mathrm{in}}}$ are learnable weight blocks, and $\mathbf{a}\in\mathbb{R}^{C_{\mathrm{out}}}$ is the shared bias.

**Proposition B.1.** The linear layer f is $\mathcal{M}_c$-equivariant:

$$
f (\mathcal {M} _ {c} \mathbf {x}) = \mathcal {M} _ {c} f (\mathbf {x}). \tag {11}
$$

Proof. Direct substitution yields

$$
f (\mathcal {M} _ {c} \mathbf {x}) = \left[ \begin{array}{c} A \mathbf {x} ^ {(2)} + B \mathbf {x} ^ {(1)} + \mathbf {a} \\ B \mathbf {x} ^ {(2)} + A \mathbf {x} ^ {(1)} + \mathbf {a} \end{array} \right] = \mathcal {M} _ {c} \left[ \begin{array}{c} A \mathbf {x} ^ {(1)} + B \mathbf {x} ^ {(2)} + \mathbf {a} \\ B \mathbf {x} ^ {(1)} + A \mathbf {x} ^ {(2)} + \mathbf {a} \end{array} \right] = \mathcal {M} _ {c} f (\mathbf {x}).
$$

**Equivariant MLP** The equivariant MLP follows the standard MLP form, except that each linear layer is replaced with an equivariant linear layer $f_{\ell}$:

$$
F _ {\mathrm{MLP}} (\mathbf {x}) = f _ {L} \Big (\sigma \big (f _ {L - 1} (\dots \sigma (f _ {1} (\mathbf {x})) \dots) \big) \Big), \tag {12}
$$

where $\sigma$ denotes the activation function.

**Proposition B.2.** The equivariant MLP $F_{\mathrm{MLP}}$ is M<sub>c</sub>-equivariant:

$$
F _ {\mathrm{MLP}} (\mathcal {M} _ {c} \mathbf {x}) = \mathcal {M} _ {c} F _ {\mathrm{MLP}} (\mathbf {x}). \tag {13}
$$

Proof. Let

$$
G _ {\ell} = \left\{ \begin{array}{l l} \sigma \circ f _ {\ell}, & \ell = 1, \dots , L - 1, \\ f _ {L}, & \ell = L. \end{array} \right.
$$

By Proposition B.1, each equivariant linear layer $f_{\ell}$ commutes with $\mathcal{M}_c$. Since σ is applied elementwise, it also commutes with $\mathcal{M}_c$. Hence every $G_{\ell}$ is $\mathcal{M}_c$-equivariant. Because a composition of equivariant maps is equivariant,

$$
F _ {\mathrm{MLP}} = G _ {L} \circ G _ {L - 1} \circ \dots \circ G _ {1}
$$

also satisfies

$$
F _ {\mathrm{MLP}} (\mathcal {M} _ {c} \mathbf {x}) = \mathcal {M} _ {c} F _ {\mathrm{MLP}} (\mathbf {x}).
$$

**Equivariant GRU** The equivariant GRU follows the standard update rule, with $\mathbf{h}_{t} = F_{\mathrm{GRU}}(\mathbf{x}_t,\mathbf{h}_{t - 1})$, where all affine transformations use the same block-structured parameterization as the equivariant linear layer:

$$
\left\{ \begin{array}{l} \mathbf {r} _ {t} = \sigma \left(W _ {\mathrm{ir}} \mathbf {x} _ {t} + \mathbf {b} _ {\mathrm{ir}} + W _ {\mathrm{hr}} \mathbf {h} _ {t - 1} + \mathbf {b} _ {\mathrm{hr}}\right), \\ \mathbf {z} _ {t} = \sigma \left(W _ {\mathrm{iz}} \mathbf {x} _ {t} + \mathbf {b} _ {\mathrm{iz}} + W _ {\mathrm{hz}} \mathbf {h} _ {t - 1} + \mathbf {b} _ {\mathrm{hz}}\right), \\ \mathbf {n} _ {t} = \tanh \left(W _ {\mathrm{in}} \mathbf {x} _ {t} + \mathbf {b} _ {\mathrm{in}} + \mathbf {r} _ {t} \odot (W _ {\mathrm{hn}} \mathbf {h} _ {t - 1} + \mathbf {b} _ {\mathrm{hn}})\right), \\ \mathbf {h} _ {t} = (\mathbf {1} - \mathbf {z} _ {t}) \odot \mathbf {n} _ {t} + \mathbf {z} _ {t} \odot \mathbf {h} _ {t - 1}. \end{array} \right. \tag {14}
$$

Here, $\mathbf{x}_t\in \mathbb{R}^{2C_{\mathrm{in}}}$ denotes the input feature at time $t; \mathbf{h}_{t-1}$ and $h_{t}$ are the previous and updated hidden states in $\mathbb{R}^{2C_{\mathrm{h}}}$ , and $\mathbf{r}_t, \mathbf{z}_t$ , and $n_{t}$ denote the reset gate, update gate, and candidate hidden state, respectively.

**Proposition B.3.** The one-step GRU update is equivariant under channel exchange:

$$
F _ {\mathrm{GRU}} \big (\mathcal {M} _ {c} \mathbf {x} _ {t}, \mathcal {M} _ {c} \mathbf {h} _ {t - 1} \big) = \mathcal {M} _ {c} F _ {\mathrm{GRU}} (\mathbf {x} _ {t}, \mathbf {h} _ {t - 1}). \tag {15}
$$

Proof. By Proposition B.1, all affine maps in the GRU update commute with $\mathcal{M}_c$. Since σ, tanh, subtraction from 1, and the Hadamard product are all pointwise operations, they also commute with $\mathcal{M}_c$. Therefore

$$
\mathbf {r} _ {t} ^ {\prime} = \mathcal {M} _ {c} \mathbf {r} _ {t}, \quad \mathbf {z} _ {t} ^ {\prime} = \mathcal {M} _ {c} \mathbf {z} _ {t}.
$$

For the candidate hidden state,

$$
\begin{array}{l} \mathbf {n} _ {t} ^ {\prime} = \tanh \Big (W _ {\mathrm{in}} \mathcal {M} _ {c} \mathbf {x} _ {t} + \mathbf {b} _ {\mathrm{in}} + \mathbf {r} _ {t} ^ {\prime} \odot \left(W _ {\mathrm{hn}} \mathcal {M} _ {c} \mathbf {h} _ {t - 1} + \mathbf {b} _ {\mathrm{hn}}\right) \Big) \\ = \tanh \Big (\mathcal {M} _ {c} \big (W _ {\mathrm{in}} \mathbf {x} _ {t} + \mathbf {b} _ {\mathrm{in}} + \mathbf {r} _ {t} \odot (W _ {\mathrm{hn}} \mathbf {h} _ {t - 1} + \mathbf {b} _ {\mathrm{hn}}) \big) \Big) = \mathcal {M} _ {c} \mathbf {n} _ {t}. \\ \end{array}
$$

Hence

$$
\begin{array}{l} F _ {\mathrm{GRU}} (\mathcal {M} _ {c} \mathbf {x} _ {t}, \mathcal {M} _ {c} \mathbf {h} _ {t - 1}) = (\mathbf {1} - \mathbf {z} _ {t} ^ {\prime}) \odot \mathbf {n} _ {t} ^ {\prime} + \mathbf {z} _ {t} ^ {\prime} \odot \mathcal {M} _ {c} \mathbf {h} _ {t - 1} \\ = \mathcal {M} _ {c} \bigl ((\mathbf {1} - \mathbf {z} _ {t}) \odot \mathbf {n} _ {t} + \mathbf {z} _ {t} \odot \mathbf {h} _ {t - 1} \bigr) = \mathcal {M} _ {c} F _ {\mathrm{GRU}} (\mathbf {x} _ {t}, \mathbf {h} _ {t - 1}). \\ \end{array}
$$

**Equivariant Convolution Layer** We define the equivariant convolutional layers using cross-correlation and symmetry-constrained kernels. For an input feature map $\mathbf{x} \in \mathbb{R}^{C_{\mathrm{in}} \times H \times W}$ , let $\bar{\mathbf{x}}\in\mathbb{R}^{C_{\mathrm{in}}\times\bar{H}\times\bar{W}}$ denote its padded version, where $\bar{H} = H + 2p_{H}$ and $\bar{W} = W + 2p_{W}$ . Given a convolution kernel k $\in \mathbb{R}^{C_{\mathrm{out}}\times C_{\mathrm{in}}\times K_H\times K_W}$ , we define cross-correlation with stride s as

$$
(\mathbf {x} \star \mathbf {k}) _ {o, h, w} = \sum_ {i = 1} ^ {C _ {\mathrm{in}}} \sum_ {u = 1} ^ {K _ {H}} \sum_ {v = 1} ^ {K _ {W}} \mathbf {k} _ {o, i, u, v} \bar {\mathbf {x}} _ {i, (h - 1) s + u, (w - 1) s + v}. \tag {16}
$$

Here, $h = 1,\dots ,H_{o}$ and $w = 1,\dots ,W_{o}$ , where $H_{o} = \lfloor (\bar{H} -K_{H}) / s\rfloor +1$ and $W_{o} = \lfloor (\bar{W} -K_{W}) / s\rfloor +1$. When $s > 1$ , we assume $\bar{W} - K_W$ is divisible by s so that horizontal sampling grid remains aligned under flipping. To describe mirror equivariance in the spatial domain, we define the horizontal flip operator on padded feature maps and kernels as

$$
\left[ \mathcal {M} _ {\mathrm{2D}} \bar {\mathbf {x}} \right] _ {i, h, w} = \bar {\mathbf {x}} _ {i, h, \bar {W} + 1 - w}, \quad \left[ \mathcal {M} _ {\mathrm{2D}} \mathbf {k} \right] _ {o, i, u, v} = \mathbf {k} _ {o, i, u, K _ {W} + 1 - v}. \tag {17}
$$

An ordinary image does not explicitly contain paired symmetry channels. We therefore use a lift convolution to map it to a symmetry-structured representation:

$$
f _ {1} (\mathbf {x}) = \mathbf {x} \star K _ {1} + \mathbf {b} _ {1}, \quad K _ {1} = \left[ \begin{array}{c} \mathbf {k} _ {1} \\ \mathcal {M} _ {2 \mathrm{D}} \mathbf {k} _ {1} \end{array} \right], \quad \mathbf {b} _ {1} = \left[ \begin{array}{c} \mathbf {a} _ {1} \\ \mathbf {a} _ {1} \end{array} \right]. \tag {18}
$$

Here, $\mathbf{k}_1 \in \mathbb{R}^{C_{\mathrm{out}} \times C_{\mathrm{in}} \times K_H \times K_W}$ is a learnable kernel, and $\mathbf{a}_1 \in \mathbb{R}^{C_{\mathrm{out}}}$ is a shared bias. After lifting, the subsequent layers preserve the symmetry-structured representation through constrained kernels. Each non-lift convolution is defined as

$$
f _ {\mathrm{nl}} (\mathbf {x}) = \mathbf {x} \star K _ {\mathrm{nl}} + \mathbf {b} _ {\mathrm{nl}}, \quad \mathbf {x} = \left[ \begin{array}{c} \mathbf {x} ^ {(1)} \\ \mathbf {x} ^ {(2)} \end{array} \right], \quad K _ {\mathrm{nl}} = \left[ \begin{array}{c c} \mathbf {k} _ {\mathrm{a}} & \mathbf {k} _ {\mathrm{b}} \\ \mathcal {M} _ {2 \mathrm{D}} \mathbf {k} _ {\mathrm{b}} & \mathcal {M} _ {2 \mathrm{D}} \mathbf {k} _ {\mathrm{a}} \end{array} \right], \quad \mathbf {b} _ {\mathrm{nl}} = \left[ \begin{array}{c} \mathbf {a} _ {\mathrm{nl}} \\ \mathbf {a} _ {\mathrm{nl}} \end{array} \right]. \tag {19}
$$

Here, $\mathbf{x}^{(1)},\mathbf{x}^{(2)}\in\mathbb{R}^{C_{\mathrm{in}}\times H\times W}$ are the two symmetry branches, $\mathbf{k_a}, \mathbf{k_b} \in \mathbb{R}^{C_{\mathrm{out}} \times C_{\mathrm{in}} \times K_H \times K_W}$ are learnable kernels, and $\mathbf{a}_{\mathrm{nl}}\in\mathbb{R}^{C_{\mathrm{out}}}$ is a shared bias.

**Lemma B.4.** Cross-correlation satisfies

$$
(\mathcal {M} _ {\mathrm{2D}} \mathbf {x}) \star \mathbf {k} = \mathcal {M} _ {\mathrm{2D}} \big (\mathbf {x} \star (\mathcal {M} _ {\mathrm{2D}} \mathbf {k}) \big). \tag {20}
$$

Proof. For the left-hand side,

$$
\left[ \left(\mathcal {M} _ {\mathrm{2D}} \mathbf {x}\right) \star \mathbf {k} \right] _ {o, h, w} = \sum_ {i, u, v} \mathbf {k} _ {o, i, u, v} \bar {\mathbf {x}} _ {i, (h - 1) s + u, \bar {W} + 1 - (w - 1) s - v}.
$$

For the right-hand side, substituting $v^{\prime} = K_{W} + 1 - v$ gives

$$
\left[ \mathcal {M} _ {\mathrm{2D}} (\mathbf {x} \star (\mathcal {M} _ {\mathrm{2D}} \mathbf {k})) \right] _ {o, h, w} = \sum_ {i, u, v ^ {\prime}} \mathbf {k} _ {o, i, u, v ^ {\prime}} \bar {\mathbf {x}} _ {i, (h - 1) s + u, (W _ {o} - w) s + K _ {W} + 1 - v ^ {\prime}}.
$$

Using $W_{o} = \frac{\bar{W} - K_{W}}{s} +1$ and the alignment assumption, the last index equals

$$
\bar {W} + 1 - (w - 1) s - v ^ {\prime},
$$

so the two expressions coincide.

**Proposition B.5.** The lift convolution satisfies

$$
f _ {1} (\mathcal {M} _ {2 \mathrm{D}} \mathbf {x}) = \mathcal {M} _ {c} \mathcal {M} _ {2 \mathrm{D}} (f _ {1} (\mathbf {x})). \tag {21}
$$

Proof. By Lemma B.4,

$$
(\mathcal {M} _ {\mathrm{2D}} \mathbf {x}) \star \mathbf {k} _ {\mathrm{l}} = \mathcal {M} _ {\mathrm{2D}} \big (\mathbf {x} \star (\mathcal {M} _ {\mathrm{2D}} \mathbf {k} _ {\mathrm{l}}) \big), \qquad (\mathcal {M} _ {\mathrm{2D}} \mathbf {x}) \star (\mathcal {M} _ {\mathrm{2D}} \mathbf {k} _ {\mathrm{l}}) = \mathcal {M} _ {\mathrm{2D}} (\mathbf {x} \star \mathbf {k} _ {\mathrm{l}}).
$$

Hence

$$
f _ {1} (\mathcal {M} _ {2 \mathrm{D}} \mathbf {x}) = \left[ \begin{array}{c} \mathcal {M} _ {2 \mathrm{D}} \big (\mathbf {x} \star (\mathcal {M} _ {2 \mathrm{D}} \mathbf {k} _ {1}) + \mathbf {a} _ {1} \big) \\ \mathcal {M} _ {2 \mathrm{D}} \big (\mathbf {x} \star \mathbf {k} _ {1} + \mathbf {a} _ {1} \big) \end{array} \right] = \mathcal {M} _ {c} \mathcal {M} _ {2 \mathrm{D}} f _ {1} (\mathbf {x}).
$$

**Proposition B.6.** The non-lift convolution satisfies

$$
f _ {\mathrm{nl}} \big (\mathcal {M} _ {c} \mathcal {M} _ {2 \mathrm{D}} \mathbf {x} \big) = \mathcal {M} _ {c} \mathcal {M} _ {2 \mathrm{D}} f _ {\mathrm{nl}} (\mathbf {x}). \tag {22}
$$

Proof. Let

$$
y _ {1} = \mathbf {x} ^ {(1)} \star \mathbf {k} _ {\mathrm{a}} + \mathbf {x} ^ {(2)} \star \mathbf {k} _ {\mathrm{b}} + \mathbf {a} _ {\mathrm{nl}}, \quad y _ {2} = \mathbf {x} ^ {(1)} \star \left(\mathcal {M} _ {2 \mathrm{D}} \mathbf {k} _ {\mathrm{b}}\right) + \mathbf {x} ^ {(2)} \star \left(\mathcal {M} _ {2 \mathrm{D}} \mathbf {k} _ {\mathrm{a}}\right) + \mathbf {a} _ {\mathrm{nl}}.
$$

Then

$$
f _ {\mathrm{nl}} (\mathbf {x}) = \left[ \begin{array}{c} y _ {1} \\ y _ {2} \end{array} \right].
$$

Using Lemma B.4,

$$
f _ {\mathrm{nl}} (\mathcal {M} _ {c} \mathcal {M} _ {\mathrm{2D}} \mathbf {x}) = \left[ \begin{array}{c} \mathcal {M} _ {\mathrm{2D}} y _ {2} \\ \mathcal {M} _ {\mathrm{2D}} y _ {1} \end{array} \right] = \mathcal {M} _ {c} \mathcal {M} _ {\mathrm{2D}} f _ {\mathrm{nl}} (\mathbf {x}).
$$

**Equivariant CNN** The equivariant CNN is constructed by composing the layer-wise equivariant convolutions defined above. It consists of one lift convolution $f_{1}$ followed by N - 1 non-lift convolutions $f_{\mathrm{nl}}^{i}$ :

$$
F _ {\mathrm{CNN}} (\mathbf {x}) = f _ {\mathrm{nl}} ^ {N - 1} \bigg (\sigma \big (f _ {\mathrm{nl}} ^ {N - 2} (\dots \sigma (f _ {\mathrm{nl}} ^ {1} (\sigma (f _ {\mathrm{l}} (\mathbf {x})))) \dots) \big) \bigg). \tag {23}
$$

Let $F_{\mathrm{CNN}}(\mathbf{x})\in \mathbb{R}^{2C_N\times H_N\times W_N}$ denote the output feature map of the equivariant CNN, where $H_{N}$ and $W_{N}$ are its spatial height and width.

**Proposition B.7.** The equivariant CNN satisfies

$$
F _ {\mathrm{CNN}} (\mathcal {M} _ {2 \mathrm{D}} \mathbf {x}) = \mathcal {M} _ {c} \mathcal {M} _ {2 \mathrm{D}} F _ {\mathrm{CNN}} (\mathbf {x}). \tag {24}
$$

Proof. Let

$$
T := \mathcal {M} _ {c} \mathcal {M} _ {\mathrm{2D}}.
$$

By Proposition B.5, the lift convolution is T-equivariant. By Proposition B.6, each non-lift convolution is also T-equivariant. Since σ is applied element-wise, it commutes with both channel exchange and horizontal flipping, and hence with T. Therefore every layer in the composition defining F<sub>CNN</sub> is T-equivariant. By closure under composition,

$$
F _ {\mathrm{CNN}} (\mathcal {M} _ {2 \mathrm{D}} \mathbf {x}) = T F _ {\mathrm{CNN}} (\mathbf {x}) = \mathcal {M} _ {c} \mathcal {M} _ {2 \mathrm{D}} F _ {\mathrm{CNN}} (\mathbf {x}).
$$

**Corollary B.8.** If the output feature map has spatial resolution $1 \times 1$ , then

$$
F _ {\mathrm{CNN}} (\mathcal {M} _ {2 \mathrm{D}} \mathbf {x}) = \mathcal {M} _ {c} F _ {\mathrm{CNN}} (\mathbf {x}). \tag {25}
$$

**Theorem B.9.** Let $E_{\phi}^{(k)}, k \in \{f, b, p\}$ denote the mapping from the symmetry-structured proprioception $\bar{\mathbf{o}}_t^p$ and the image $\mathbf{I}_{t}$ to the k-th latent head $\hat{\mathbf{z}}_t^k$ in the encoder used in Sec. 3.3. Then each latent head is equivariant under the joint action of channel exchange on proprioception and horizontal reflection on images:

$$
E _ {\phi} ^ {(k)} (\mathcal {M} _ {c} \bar {\mathbf {o}} _ {t} ^ {p}, \mathcal {M} _ {2 \mathrm{D}} \mathbf {I} _ {t}) = \mathcal {M} _ {c} E _ {\phi} ^ {(k)} (\bar {\mathbf {o}} _ {t} ^ {p}, \mathbf {I} _ {t}), \tag {26}
$$

where $\mathcal{M}_c$ denotes the mirror operator acting on the k-th latent head.

Proof. The encoder in Sec. 3.3 consists of an equivariant proprioceptive MLP, an equivariant visual CNN, a GRU applied to their concatenated features, a fusion MLP, and the k-th latent head.

First, the proprioceptive branch is implemented by equivariant MLPs. By Proposition B.2, each such MLP is $\mathcal{M}_c$-equivariant. Hence the proprioceptive feature transforms equivariantly under channel exchange.

Second, the visual branch is implemented by an equivariant CNN. By Proposition B.7, the CNN satisfies

$$
F _ {\mathrm{CNN}} (\mathcal {M} _ {\mathrm{2D}} \mathbf {x}) = \mathcal {M} _ {c} \mathcal {M} _ {\mathrm{2D}} F _ {\mathrm{CNN}} (\mathbf {x}).
$$

For the architecture used in this work, the output spatial resolution is $1\times 1$ . Hence, by Corollary B.8, the visual feature produced by the CNN satisfies

$$
F _ {\mathrm{CNN}} (\mathcal {M} _ {\mathrm{2D}} \mathbf {I} _ {t}) = \mathcal {M} _ {c} F _ {\mathrm{CNN}} (\mathbf {I} _ {t}).
$$

Next, let $\oplus$ denote feature concatenation along the symmetry-structured channel dimension. Since both proprioceptive and visual features transform under the same channel-exchange operator, concatenation preserves equivariance:

$$
(\mathcal {M} _ {c} \mathbf {u}) \oplus (\mathcal {M} _ {c} \mathbf {v}) = \mathcal {M} _ {c} (\mathbf {u} \oplus \mathbf {v}).
$$

The concatenated feature is then processed by the GRU. By Proposition B.3, the GRU is $\mathcal{M}_c$ equivariant. Its output is further mapped by the fusion MLP, which is also $\mathcal{M}_c$-equivariant by Proposition B.2.

Finally, the fused feature is mapped to the k-th latent head by an equivariant head mapping. By Proposition B.2, this mapping is equivariant with respect to $\mathcal{M}_c$ on both its input and output. Combining the equivariance of the proprioceptive MLP, the visual CNN, the feature concatenation, the GRU, the fusion MLP, and the final head yields

$$
E _ {\phi} ^ {(k)} (\mathcal {M} _ {c} \bar {\mathbf {o}} _ {t} ^ {p}, \mathcal {M} _ {\mathrm{2D}} \mathbf {I} _ {t}) = \mathcal {M} _ {c} E _ {\phi} ^ {(k)} (\bar {\mathbf {o}} _ {t} ^ {p}, \mathbf {I} _ {t}).
$$

This completes the proof.

## C Efficient Depth Rendering with Self-Occlusion

To synthesize depth observations consistent with deployment-time sensing, we ray-cast against both the static terrain mesh and the robot’s dynamic link meshes. A naive implementation would update dynamic mesh poses and repeatedly refit the corresponding ray-query acceleration structures, such as bounding volume hierarchies (BVHs), at every simulation step, which quickly becomes a bottleneck in massively parallel training. To avoid this overhead, we keep each mesh in its local frame and instead transform each camera ray from the world frame into the queried mesh frame before ray-mesh intersection. Because these transformations are rigid, hit distances remain directly comparable across meshes. This yields an efficient depth renderer with self-occlusion, implemented in NVIDIA Warp [50], for large-scale GPU-parallel simulation. The procedure is summarized in Algorithm 1.

Algorithm 1: Efficient Depth Rendering with Self-Occlusion

<div class="docvortex-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Require: terrain mesh $\mathcal{M}^{\text{ter}}$ with pose $(\mathbf{p}^{\text{ter}}, \mathbf{R}^{\text{ter}})$; per-link meshes $\{\mathcal{M}_{j}^{\ell}\}_{j=1}^{N^{\ell}}$ with per-env link poses $\{(\mathbf{p}_{j,e}^{\ell}, \mathbf{R}_{j,e}^{\ell})\}$; per-env camera poses $\{(\mathbf{p}_{e}^{\text{cam}}, \mathbf{R}_{e}^{\text{cam}})\}_{e=1}^{N^{\text{env}}}$; half-FoV tangents $(\tan_{x,e}, \tan_{y,e})$; depth bounds $(d_{\min}, d_{\max})$.
Ensure: clipped camera-depth maps $\mathbf{D} \in \mathbb{R}^{N^{\text{env}} \times H \times W}$.
    ▷ Parallel mesh-based occluder rendering with one thread per pixel
    for each pixel $(e, h, w) \in [N^{\text{env}}] \times [H] \times [W]$ in parallel do
        Image-plane ray coordinates: $t_x \leftarrow (2(w - \frac{1}{2})/W - 1) \tan_{x,e}, t_y \leftarrow (2(h - \frac{1}{2})/H - 1) \tan_{y,e}$
        World frame ray origin: $\mathbf{o} \leftarrow \mathbf{p}_e^{\text{cam}}$
        World frame ray direction: $\mathbf{d} \leftarrow \text{Normalize}(\text{Rot}(\mathbf{R}_e^{\text{cam}}, [t_x, t_y, -1]^{\top}))$
        Terrain frame ray: $(\mathbf{o}^{\text{ter}}, \mathbf{d}^{\text{ter}}) \leftarrow \text{Transform}^{-1}((\mathbf{p}^{\text{ter}}, \mathbf{R}^{\text{ter}}), (\mathbf{o}, \mathbf{d}))$
        Terrain hit distance: $t^{\text{ter}} \leftarrow \text{RayQuery}(\mathcal{M}^{\text{ter}}, \mathbf{o}^{\text{ter}}, \mathbf{d}^{\text{ter}})$
        Initialize nearest self-occlusion distance: $t^{\text{occ}} \leftarrow +\infty$
        for $j = 1$ to $N^{\ell}$ do
            Link frame ray: $(\mathbf{o}_j^\ell, \mathbf{d}_j^\ell) \leftarrow \text{Transform}^{-1}((\mathbf{p}_{j,e}^\ell, \mathbf{R}_{j,e}^\ell), (\mathbf{o}, \mathbf{d}))$
            Link hit distance: $t_j^\ell \leftarrow \text{RayQuery}(\mathcal{M}_j^\ell, \mathbf{o}_j^\ell, \mathbf{d}_j^\ell)$
            $t^{\text{occ}} \leftarrow \min(t^{\text{occ}}, t_j^\ell)$
            if $t^{\text{occ}} \leq d_{\min}$ then break
        end for
        Convert ray distance to camera $z$-depth: $c \leftarrow (1 + t_x^2 + t_y^2)^{-1/2}$
        $\mathbf{D}[e, h, w] \leftarrow \text{clamp}(c \cdot \min(t^{\text{ter}}, t^{\text{occ}}), d_{\min}, d_{\max})$
    end for
    return D
</div>

## D Real-World Deployment Details

We deploy our policy on the AgiBot X2 humanoid robot, which has 29 joints, stands 1.31 m tall, and weighs approximately 39 kg. A forward-facing Intel RealSense D435i depth camera is mounted at the waist and pitched downward by $50^{\circ}$ relative to the horizontal plane. The camera provides horizontal and vertical fields of view of $87^{\circ}$ and $58^{\circ}$, respectively. Raw $640\times 360$ depth images are filtered, downsampled, and hole-filled using the Intel RealSense SDK, and then cropped to a resolution of $36\times 36$ before being fed into the policy. Depth observations are streamed to the controller at 60 Hz.

For onboard execution, we establish a 1 kHz communication pipeline between the motion control unit (RK3588) and the inference unit (Jetson AGX Orin) via lightweight ROS 2 topic-based messaging. Policy inference runs with ONNX Runtime at 50 Hz and outputs target joint positions for all 21 policy-controlled joints. During deployment, each actuated joint is assigned an individual proportional gain $K_{p}$, derivative gain $K_{d}$, and action scale, as summarized in Table 14.

| Joint Name | $K_p$ | $K_d$ | Action Scale |
| --- | --- | --- | --- |
| Hip pitch | 120 | 4 | 0.25 |
| Hip yaw | 100 | 2 | 0.25 |
| Hip roll | 100 | 2 | 0.25 |
| Knee | 120 | 4 | 0.25 |
| Ankle pitch | 40 | 2.0 | 0.25 |
| Ankle roll | 20 | 1.0 | 0.25 |
| Waist yaw | 100 | 3 | 0.2 |
| Shoulder pitch | 30 | 1 | 0.2 |
| Shoulder roll | 30 | 1 | 0.2 |
| Shoulder yaw | 30 | 1 | 0.2 |
| Elbow | 30 | 1 | 0.2 |

Table 14: Joint-wise deployment gains and action scales.

## E Cross-Platform Validation

To evaluate the generalizability of SSR across robotic platforms, we conduct cross-platform validation on the full-size DEEP Robotics DR02 humanoid. We retrain SSR from scratch using the same optimization hyperparameters, rewards, action scales, and camera/depth preprocessing as for AgiBot X2. The same source motions are automatically retargeted to DR02; only the deployment PD gains are adapted. To account for its longer feet, the minimum stair tread in the training curriculum is increased from 25 to 33 cm, while all other terrain parameters remain unchanged. Compared with AgiBot X2, DR02 differs substantially in physical scale and dynamics, standing at roughly 1.8 m tall and weighing around 70 kg. Despite these embodiment differences, SSR can be instantiated effectively on the new platform. As reported in Table 15 and illustrated in Fig. 11, the policy achieves high success rates across representative lab-level terrains, while maintaining precise foothold placement and coordinated, natural whole-body motion. These results indicate that SSR is not tightly coupled to a specific hardware configuration and exhibits promising cross-platform applicability across distinct humanoid embodiments.

| Terrain | Settings | Success Rate |
| --- | --- | --- |
| Stairs Up | 15 / 40 cm | 100.0% (20/20) |
| Stairs Down | 15 / 40 cm | 100.0% (20/20) |
| Gap | 80 cm | 100.0% (20/20) |
| Platform | 45 cm | 95.0% (19/20) |

Table 15: Cross-platform real-world lab-level traversal performance on DEEP Robotics DR02. Success rates are computed over 20 trials per terrain.

![](images/page_23_image_10.webp)

<details>
<summary>natural_image</summary>

Key frames of the DR02 humanoid traversing stairs, an 80 cm gap, and a 45 cm platform.
</details>

Figure 11: Key frames of cross-platform laboratory deployment on the full-size DEEP Robotics DR02 humanoid. The SSR policy successfully traverses stairs, an 80 cm gap, and a 45 cm platform, demonstrating its cross-platform generalization.
