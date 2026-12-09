<div id="sayuri-art" align="center">
    <br/>
    <img src="./img/sayuri-art.PNG" alt="Sayuri Art" width="768"/>
    <h3>Sayuri — Muon × AlphaZero Experimental Fork</h3>
</div>

# Chasing the Shadow of SAI: The Mariage of AlphaZero and the Muon Optimizer

> *« Le hasard seul est à la source de toute nouveauté, de toute création dans la biosphère. »*  
> *(“Chance alone is at the source of every innovation, of all creation in the biosphere.”)*  
> — **Jacques Monod**, *Le Hasard et la Nécessité* (Chapitre VII : Évolution)

> **🚀 TL;DR — Can compact Hybrid and Pure Attention trunks match a classic engine using a Muon-based RL pipeline?**
> * **Compact models, comparable strength:** Within a training pipeline incorporating **Muon and Gumbel AlphaZero**, a 6-block Hybrid ResNet-Transformer (`b6xc128h32`) reached playing strength statistically indistinguishable from the larger `SAI b8c160` in 9x9 Go (`52.25%` point win rate over 200 games, 95% CI ≈ `46.4–58.1%`, or `−25 to +57 Elo`).
> * **Transfer to Pure Attention Trunk (`TTTT`):** Applying the same training recipe—without convolutional residual blocks in the trunk, without hyperparameter retuning, and using standard un-split Muon (`UseHeadSplitMuon: false`)—to a 4-block **Pure Attention Trunk (`b4xc128h16`)** achieved smooth convergence and parity with `SAI b8c160` under both standard un-split Muon (`54.00%` / `+28 Elo`, tuned inference) and head-split Muon (`50.50%` / `+3 Elo` under standard inference; `55.75%` / `+40 Elo` under opponent-tuned inference). *(Note: FFN depthwise convolutions and RepLK heads remain active per default config.)*
> * **Single-GPU Trajectory:** The full system reached `SAI`-level parity in `300K–310K` steps (~400K self-play games) on a single GPU without warm restarts, using a 3-personality MCTS mixture to counter mode collapse.
> * **Reproducible recipe, with limits:** Full configs, loss curves, and hyperparameters are included. Results come from single training runs per configuration without an equal-budget SGD/Adam baseline (see [Section 8: Limitations & Future Work](#8-limitations--future-work)).

This repository contains experimental results, training configurations, and logs aimed at reaching the playing strength of **SAI** (*Sensible Artificial Intelligence*) using compact **Hybrid ResNet-Transformer** and **Pure Attention Trunk** architectures trained with **Muon** and **Gumbel AlphaZero** on top of the open-source Sayuri engine.

> **📦 Precompiled Windows Binaries & Trained Weights:**  
> Precompiled **9x9-specialized Windows (`x64`) TensorRT binaries** (`CUDA 12.9 / TRT 10.13` and `CUDA 13.4 / TRT 11.3`) are available on the **[GitHub Releases](../../releases)** page.  
> Trained `.onnx` network weights for each experiment (such as `Exp 7` and `TTTT`) can be downloaded directly from [`./experimental_results`](./experimental_results). For **Linux** or custom builds, please compile from source using [Section 11: Requirements, Build & Configuration Reference](#11-requirements-build--configuration-reference).

> **📝 Revision Note:**  
> While `Exp 1–8` were conducted with head-split orthogonalization enabled in the Muon optimizer (`UseHeadSplitMuon: true`), community discussions around KataGo and Muon suggest that head-splitting does not consistently yield clear improvements. To isolate this variable directly, we added a controlled single-variable ablation on our Pure Attention Trunk (`b4xc128h16`, comparing `UseHeadSplitMuon: false` vs. `true` under identical hyperparameters and inference flags; see [Section 7.1](#71-head-split-muon-ablation-useheadsplitmuon-true-vs-false)).

---

## 🧭 Quick Navigation

* 📊 **[Benchmark Summary](#2-cross-experiment-benchmark-summary-vs-sai-b8c160--upstream-sayuri)** — 200-game match results vs. `SAI b8c160` (`Exp 1` – `Exp 7`) & `Sayuri b12xc384nbt`
* 📝 **[Experiment-by-Experiment Technical Breakdown](./docs/exp_report.md)** — Detailed analysis, loss curves, and failure modes
* 📁 **[Experimental Results & Logs](./experimental_results)** — Raw evaluation outputs and training records
* ⚙ **[Sample Training Configs](./bash/configs/sample)** — Ready-to-use `selfplay-setting.json` presets
* 🧪 **[Symmetry Fix & Single-Stage Stress Tests (`Exp 8` & `Exp 8V`)](#6-symmetry-fix--single-stage-stress-tests-exp-8--exp-8v)** — Symmetry bugfix, single-stage validation (`300K SWA`), and RTX 5060 reproduction steps
* 🧩 **[Architecture Generalization: Pure Attention Trunk (`TTTT`)](#7-architecture-generalization-pure-attention-trunk-b4xc128h16--tttt)** — Recipe transfer to a 4-block pure attention trunk under un-split (54.00% tuned) & head-split Muon (50.50% standard / 55.75% tuned vs. SAI b8c160)
* 🔭 **[Limitations & Future Work](#8-limitations--future-work)** — Statistical caveats, NorMuon, Aurora, late-stage `ns_steps` decay, ablations & auto-curriculum
* 🌐 **[Speculative Analogies for Big Data](#10-speculative-analogies-diversity-preservation-beyond-go)** — Interpretive parallels on diversity preservation and echo chambers
* 🛠 **[Requirements, Build & Configuration Reference](#11-requirements-build--configuration-reference)** — C++ ONNX Runtime / TensorRT compilation steps & parameter definitions

---

## About SAI (Sensible Artificial Intelligence)

**SAI (Sensible Artificial Intelligence)** is an open-source Go engine based on the Leela Zero framework, designed to handle variable komi and handicap games.

### History & Developers
* **Developers:** Developed by an Italian research team led by Francesco Morandin (along with Gianluca Amato, Rosa Gini, Carlo Metta, Maurizio Parton, Gian-Carlo Pascutto, and Marco Fantozzi).
* **Release Period:** 2018 – 2019

### Key Features
* **Variable Komi & Handicap Support:** Evaluates win rates across different komi values by modeling them with a sigmoid function.
* **Self-Play Reinforcement Learning:** Trained purely through self-play without relying on human game records.
* **Score Margin Estimation:** Capable of estimating score differences and targeting higher margins rather than just maximizing win probability.

### References
* [SAI, a Sensible Artificial Intelligence that plays Go (arXiv:1809.03928, 2018)](https://arxiv.org/abs/1809.03928)
* [SAI: a Sensible Artificial Intelligence that plays with handicap and targets high scores in 9x9 Go (arXiv:1905.10863, 2019)](https://arxiv.org/abs/1905.10863)
* [SAI v0.18.2 Release (`CuriosAI/sai`)](https://github.com/CuriosAI/sai/releases/tag/sai-0.18.2) — Source of the official `SAI b8c160` network file (`94619dea457de054503cec030269ce842c47055ba51e96db8fee841dfbaf05f9.gz` inside `sai-0.18.2-gpu.zip`) used in our evaluation benchmarks

---

## 1. Overview & Motivation

Using **9x9 Go (Chinese rules, Komi 7.0)** as a testbed, we evaluated a **Hybrid ResNet-Transformer architecture** trained within an integrated RL pipeline combining **Muon**, **$\mu$P width scaling**, **3-personality self-play**, and **Gumbel AlphaZero**. Within this training system, a compact **`b6xc128h32` (`RRTRRT`, 6-block, 128-channel)** network trained in a **single 310K-step cycle (~400K self-play games, batch size 256) without warm restarts** achieved playing strength **statistically indistinguishable from the larger `SAI b8c160` baseline** (`52.25%` Point Win Rate / `+16 Elo`, 95% CI: `−25 to +57 Elo`)—with balanced performance across both Black and White colors. *(Note: No same-budget SGD/Adam baseline was run, so the speed-up attributable specifically to Muon is not isolated here.)*

Applying fast-learning optimizers with large spectral update steps such as Muon to AlphaZero-style reinforcement learning carries structural risks of imbalance between data generation (MCTS) and network updates. Based on our training observations and community field notes (e.g., [Hugging Face's RL optimizer discussions](https://discuss.huggingface.co/t/sharing-field-notes-from-a-small-scale-grpo-muon-experiment/172834) and KataGo [v1.16.5](https://github.com/lightvector/KataGo/releases/tag/v1.16.5) / [v1.17.0](https://github.com/lightvector/KataGo/releases/tag/v1.17.0) release notes), we hypothesize four primary failure modes in non-stationary self-play:


* **Overfitting to non-stationary targets:** In AlphaZero, the “ground truth” (MCTS policy targets and game outcomes) constantly shifts as self-play progresses. Rapid updates risk overfitting to inaccurate early value estimates and biased trajectories, reducing search diversity and trapping the agent in a local optimum.
* **Noise amplification due to lack of variance adaptation:** Unlike Adam, Muon lacks a second-moment mechanism that attenuates step sizes when gradient variance is large. Noisy RL gradients and infrequent reward spikes are orthogonalized and applied at full scale, risking late-stage policy and value instability.
* **Runaway feedback loop with MCTS:** Network outputs (prior probabilities and state values) immediately guide subsequent MCTS search trees. When optimization outpaces self-play data generation, repeated large updates on stale replay buffer data can reinforce suboptimal moves and overestimated values.
* **Over-orthogonalization in late-stage convergence:** While Newton-Schulz orthogonalization prevents representation collapse and accelerates early exploration, maintaining full orthogonalization during final convergence (“parking”) may keep policy entropy artificially high, hindering sharp endgame precision.

This study investigates how to mitigate these risks and maintain training stability by balancing self-play data diversity against rapid parameter updates.

We built upon **[Sayuri](https://github.com/CGLemon/Sayuri.git)**—a compact open-source Go engine—by porting and integrating features largely inspired by **KataGo (v1.16–v1.18)**, **lc0**, and **KataGo_Transformer**:

* `Muon+AdamW` & `Aurora+AdamW` optimizers (ported from KataGo v1.16–v1.18)
* `TransformerAttention` encoder & `FlexAttention` (ported from KataGo v1.16–v1.18)
* `torch.onnx.export` support (ported from [KataGo_Transformer](https://github.com/hzyhhzy/KataGo_Transformer.git))
* `torch.compile` & `bfloat16` AMP support (ported from KataGo v1.16–v1.18)
* Cosine annealing LR scheduling with linear warmup
* Optional Head-Split Muon (inspired by lc0)

> **📌 Scope & Architectural Caveats (Important Notes on Generalizability):**
> * **Zero-Scratch 9x9 Self-Play Scope:** The findings, hyperparameters, and training recipes presented in this repository are derived specifically from **training AlphaZero-style 9x9 Go agents from scratch via pure self-play**. They do not necessarily transfer directly to supervised pre-training on human game records, full-sized 19x19 Go, or other board games such as Chess and Shogi.
> * **Trunk Topology (`RRTRRT`):** The 6-block hybrid trunk (`Res-Res-Trans-Res-Res-Trans`) was selected as the **lightweight, high-throughput baseline** suited to our single-GPU compute budget—it is not guaranteed to be the strength-optimal block permutation.

---

## 2. Cross-Experiment Benchmark Summary (vs. `SAI b8c160` & Upstream `Sayuri`)

All evaluation matches target **200 games** on 9x9 Chinese rules (`Komi 7.0`, `1,200 playouts/move`) using SWA weights. The `SAI b8c160` baseline was compiled specifically for 9x9 board size following `RUN-LINUX.md` in the [CuriosAI SAI repository](https://github.com/CuriosAI/sai/blob/sai/docs/RUN-LINUX.md), using the official `94619dea457de054503cec030269ce842c47055ba51e96db8fee841dfbaf05f9.gz` weights file.

> **Evaluation Metrics Note (Point Win Rate vs. Non-Loss Rate):**
> Because 9x9 Go with Komi 7.0 frequently ends in a theoretical draw (*Jigo*) under strong play, evaluating solely by Non-Loss Rate (`W + D`) can be misleading. We therefore use **Point Win Rate (`(W + 0.5 * D) / 200`)** and **Estimated Elo Difference** as our primary strength metrics alongside Non-Loss Rate.

| Experiment | Model Topology | Training & Key Innovations | Black (`W/D/L`) | White (`W/D/L`) | Total (`W/D/L`) | **Point Win Rate** | **Est. Elo Diff** | Non-Loss (`W+D`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 1 (Baseline)** | `b6xc96h32` (`96ch`) | Initial Muon + Gumbel AZ (`512K`) | 17 / 20 / 63 | 14 / 17 / 69 | 31 / 37 / 132 | `24.75%` | `-193 Elo` | `34.0%` |
| **Exp 2 (Naive Scale)** | `b6xc192h64` (`192ch`) | Muon + Restart (`392K`) | 23 / 22 / 58 | 25 / 18 / 54 | 48 / 40 / 112 | `34.00%` | `-115 Elo` | `44.0%` |
| **Exp 3 (Compact Fixes)** | `b6xc96h32` (`96ch`) | Muon + RMSNormMask (`312K`) | 31 / 26 / 39 | 21 / 13 / 70 | 52 / 39 / 109 | `35.75%` | `-102 Elo` | `45.5%` |
| **Exp 3.5 (Restart)** | `b6xc96h32` (`96ch`) | Damped Warm Restart (`312K -> 508K` trough) | 30 / 18 / 52 | 27 / 30 / 43 | 57 / 48 / 95 | `40.50%` | `-67 Elo` | `52.5%` |
| **Exp 4 (Single-Cycle)** | `b6xc128h32` (`128ch`) | Single-Cycle + `muP` Scaling (`312K`) | 40 / 19 / 40 | 26 / 29 / 46 | 66 / 48 / 86 | `45.00%` | `-35 Elo` | `57.0%` |
| **Exp 5 (Multi-Config)** | `b6xc96h32` (`96ch`) | 3-Config Mixture + 600-Playout Restart (`492K` SWA) | 11 / 26 / 52 | 22 / 21 / 68 | 33 / 47 / 120 | `28.25%` | `-162 Elo` | `40.0%` |
| **Exp 6 (Pure Gumbel)** | `b6xc96h32` (`96ch`) | 100% Pure Gumbel (`64p->96p`) + 3-Style Mixture (`312K`) | 13 / 8 / 76 | 16 / 12 / 75 | 29 / 20 / 151 | `19.50%` | `-246 Elo` | `24.5%` |
| **Exp 7 (Final Synthesis)** | **`b6xc128h32` (`128ch`)** | **2-Stage Gumbel (`128p->256p`) + 3-Style Mixture + Neutral Eval (`310K`)** | **`39 / 24 / 36`** | **`37 / 33 / 31`** | **`76 / 57 / 67`** | **`52.25%`** | **`+16 (−25 to +57)`** | **`66.5%`** |

> *Note: `Exp 7` used `--cpuct-init 0.70` for neutral evaluation, whereas `Exp 8` (below) used `--cpuct-init 0.65` (both with `--lcb-reduction 0.0` and `--score-utility-factor 0.15`).*

#### Architecture Generalization & Single-Stage Extensions (vs. `SAI b8c160`)
To test whether our stabilization recipe generalizes beyond the 2-stage hybrid trunk (`Exp 7`), we also evaluated single-stage hybrid runs (`Exp 8` / `Exp 8V`) and a **4-block Pure Attention Trunk (`b4xc128h16` / `TTTT`, no convolutional residual blocks in the trunk, standard un-split Muon)** over 200 games (`1,200` playouts/move):

| Experiment / Architecture | Trunk & Optimizer | Inference Setting | Black (`W/D/L`) | White (`W/D/L`) | Total (`W/D/L`) | **Point Win Rate** | **Est. Elo Diff** | Non-Loss (`W+D`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Exp 8` (Single-Stage)** | `b6xc128h32` (`RRTRRT`, Head-Split Muon) | Neutral (`cpuct 0.65, lcb 0.0`) | 46 / 24 / 38 | 28 / 31 / 33 | 74 / 55 / 71 | `50.75%` | `+5 Elo` | `64.5%` |
| **`Exp 8V` (Verification)** | `b6xc128h32` (`RRTRRT`, Head-Split Muon) | Tuned (`cpuct 1.1, lcb 0.30`) | 42 / 25 / 32 | 35 / 24 / 42 | 77 / 49 / 74 | `50.75%` | `+5 (−37 to +48)` | `63.0%` |
| **`Pure Attention` (`TTTT`, Un-split)** | **`b4xc128h16` (`TTTT`, Un-split Muon)** | **Tuned (`cpuct 1.1, lcb 0.30`)** | **`49 / 25 / 28`** | **`36 / 21 / 41`** | **`85 / 46 / 69`** | **`54.00%`** | **`+28 (−14 to +71)`** | **`65.5%`** |
| **`Pure Attention` (`TTTT`, Head-Split)** | **`b4xc128h16` (`TTTT`, Head-Split Muon)** | **Standard (`cpuct 0.70, lcb 0.30`)** | **`44 / 25 / 38`** | **`30 / 29 / 34`** | **`74 / 54 / 72`** | **`50.50%`** | **`+3 (−39 to +46)`** | **`64.0%`** |
| **`Pure Attention` (`TTTT`, Head-Split)** | **`b4xc128h16` (`TTTT`, Head-Split Muon)** | **Tuned (`cpuct 1.1, lcb 0.30`)** | **`40 / 23 / 31`** | **`47 / 26 / 33`** | **`87 / 49 / 64`** | **`55.75%`** | **`+40 (−2 to +83)`** | **`68.0%`** |

> *Note: `Exp 8V` and `Pure Attention (TTTT, Un-split)` were evaluated using opponent-tuned MCTS parameters, whereas `Exp 7` (`52.25%` / `+16 Elo`, zero-LCB neutral) and `Pure Attention (TTTT, Head-Split)` (`50.50%` / `+3 Elo`, standard inference) also demonstrate parity without opponent-specific tuning. See Section 7 for details.*

#### Benchmark Against Original Upstream Sayuri (`b12xc384nbt`)
To measure the ceiling of our compact architecture against a heavily scaled reference engine without our experimental additions, we also evaluated the final **`Exp 7` (`b6xc128h32`, `310K` steps, ~400K self-play games)** model against the original upstream **Sayuri `b12xc384nbt`** (12-block NestedBottleneck ResNet, `384ch`, trained for `3,592K` steps with standard `SGD`):

| Matchup (`200` Games @ `1,200` playouts) | Black (`W/D/L`) | White (`W/D/L`) | Total (`W/D/L`) | **Point Win Rate** | **Est. Elo (95% CI)** | Non-Loss (`W+D`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Exp 7 (b6xc128h32)` vs. `Sayuri b12xc384nbt`** | `15 / 21 / 64` | `15 / 21 / 64` | **`30 / 42 / 128`** | **`25.50%`** | **`-186 (−237 to −142)`** | **`36.0%`** |

### Key Highlights (`Exp 7: b6xc128h32`)
1. **Color-Balanced Parity with `SAI b8c160` (+16 Elo / 52.25% Point Win Rate):** Integrating our findings from `Exp 1 – Exp 6`, `b6xc128h32` (`RRTRRT`) achieved balanced performance across both colors—scoring 52.97% as White (37W / 33D / 31L over 101 games) and 51.52% as Black (39W / 24D / 36L over 99 games)—with a 66.5% overall non-loss rate against the larger 8-block 160ch engine.
2. **Sample & Step Trajectory vs. `Sayuri b12xc384nbt` (`−186 Elo`):** Trained for `310K` steps (batch size `256`, ~400K self-play games) compared to the `3,592K` steps of the much larger 12-block `384ch` upstream model, `Exp 7` scored `25.50%` Point Win Rate (`36.0%` non-loss), with identical results as Black and White (`15/21/64` each). *(Note: Direct step-count comparisons are illustrative only, as network capacity, batch size, and total training data budgets differ substantially.)*

---

## 3. Evolution of Experiments & Breakthroughs

### Phase 1: Limitations of Naive Scaling (`Exp 1 -> Exp 2`)
* **Problem:** Our initial `96ch` baseline (`Exp 1`) scored `-193 Elo`. Simply doubling the width to `192ch` (~4x parameters) in `Exp 2` improved performance to `-115 Elo` (`34.00%` Point Win Rate) after `392K` steps, but remained well behind `SAI b8c160`.
* **Likely Cause:** Learning rates were not scaled down to match the wider hidden layers (192ch), and unnormalized residual activations likely caused gradient instability during rapid Muon updates.


### Phase 2: Matching the 4x-Wider Exp 2 with Compact Algorithmic Fixes (`Exp 3`)
Reverting back to the compact **`b6xc96h32` (`96ch`)** model and introducing three simultaneous improvements allowed it to **match and slightly edge out the 4x larger `Exp 2` model in point estimate in `312K` steps** (`-102 Elo` vs. `-115 Elo` / `35.75%` Point Win Rate—a `+13 Elo` point difference within the `±40 Elo` match uncertainty, without isolating individual component contributions):
1. **Group-Spatial RMSNormMask:** Dividing channels into 4 groups (`24ch x 4`) with board-masked RMSNorm stabilized gradient flow at high learning rates.
2. **Full 43-Channel Tactical Inputs:** Retaining precomputed tactical features (liberties, ladders) prevented the compact network from spending capacity recomputing basic local tactics.
3. **3-Stage Self-Play Curriculum:** Gradually ramping search depth (`150 -> 350 -> 500 playouts`) while tapering opening randomness (`0.65 -> 0.45 -> 0.30`).

### Phase 3: Two Critical Traps Observed via Warm Restart (`Exp 3.5`)
To push `b6xc96h32` further, we ran a Damped Warm Restart (`312K -> 512K` steps). At the `508K` annealing trough, Point Win Rate climbed to **`40.50%` (`-67 Elo`)**, highlighting two important training dynamics:
1. **Behavioral Over-Specialization (*Jigo* Overfitting):** Tightening opening randomness (`random-opening-prob: 0.15`) and temperature (`0.85`) late in training caused the policy to collapse onto conservative draw lines. While White's Point Win Rate surged (`26.4% -> 42.0%`), Black lost its sharp win-converting variations.
2. **SWA Contamination at Cosine Annealing Cycle Boundaries:** When `LearningRateAnnealingCycle` aligned exactly with the final stopping step (`512K`), the modulo cycle reset spiked the learning rate back to its peak (`9.0e-3`) during the final 1,000 steps. Because SWA averages the trailing checkpoints (`SwaSteps: 500`), two post-spike checkpoints entered the SWA window, coinciding with a **`-50 Elo` drop in a single 200-game evaluation between `508K` (`-67 Elo`) and `512K` (`-117 Elo`)** *(note: standard error for the difference between two 200-game matches is `~±55 Elo`, though the LR spike inside the SWA averaging window was directly confirmed in training logs)*.

### Phase 4: `muP` Scaling & Finding a Single-Cycle Sweet Spot (`Exp 4`)
Synthesizing prior lessons, we designed **`b6xc128h32` (`128ch`, 4 heads)** to approach `SAI b8c160` in a **single ~300K-step cycle without warm restarts**:
* **`muP` Width Scaling Heuristic:** Scaling width from `96ch` (`Peak LR = 2.0e-2` in our PUCT-mixed schedule) to `128ch` (`4 heads x 32 dim`), we applied Muon's width scaling rule (`Peak LR = 2.0e-2 * sqrt(96 / 128) = 1.73e-2`). Tested at this single `96 -> 128ch` transfer point, the model converged cleanly without grid-searching hyperparameters.
* **Clean SWA Boundary Alignment:** Setting `WarmUpSteps: 12,000` and `LearningRateAnnealingCycle: 304,000` placed the exact cosine trough at `316,000` steps—ensuring that stopping at `312,000` steps captured pure, uncontaminated trough weights (`LR = 1.07e-4`).
* **Balanced Late-Stage Diversity:** Maintaining `random-opening-prob: 0.25`, `root-policy-temp: 0.90`, and `score-utility-factor: 0.28` in Stage 3 (`160K -> 312K`) preserved Black's attacking sharpness, reaching `-35 Elo` (`45.00%` Point Win Rate) and `scores loss: 0.0686`.

### Phase 5: Multi-Config Exploration Mixture & The Loss–Strength Gap (`Exp 5`)
To test whether generating self-play data from a mixture of distinct MCTS search personalities could enable the compact **`b6xc96h32` (`96ch`)** model to match `Exp 4` (`128ch`), we ran a two-phase experiment mixing three self-play configurations per cycle:
* **Balance (`score-utility: 0.28 -> 0.35`, `fpu-reduction: 0.35`):** Standard benchmark-aligned search.
* **Offense (`score-utility: 0.40`, `fpu-reduction: 0.15`, `root-policy-temp: 0.95`):** Broad exploration to uncover aggressive tactical variations.
* **Defense (`score-utility: 0.15 -> 0.20`, `fpu-reduction: 0.40`):** Conservative, high-winrate endgame consolidation.

After an initial `300K` multi-rule phase (`150 playouts`, Point Win Rate `20.50%`), we applied a `200K` warm restart (`LR: 6.0e-3 -> 2.0e-4`) with deeper search (`600 playouts`) and concentrated 9x9 Chinese `Komi 7.0` queries (~83% Chinese / ~17% Japanese). Stopping at the `492K` loss trough (`s492000-swa.onnx`) boosted Point Win Rate by **`+7.75%` (`+73 Elo`)** to **`28.25%` (`-162 Elo`)**, yet highlighted an important **Loss–Strength Gap**:
1. **Low Training Loss Does Not Guarantee Peak Elo:** Exp 5 recorded the lowest overall training loss among our hybrid runs (`all loss: 3.8088`, `prob loss: 1.3252`, `ownership loss: 0.7545`, `scores loss: 0.0746`). However, narrowing the rule/komi distribution in Phase 2 caused *distribution contraction*—making self-play trajectories easier for the `96ch` network to imitate without expanding its out-of-distribution generalization against `SAI b8c160`. *(Note: Because network width and rule/komi distributions differ between Exp 4 and Exp 5, raw training loss values are not directly comparable on an identical baseline; the gap primarily reflects intra-model distribution contraction between Phase 1 and Phase 2.)*
2. **Capacity Bottleneck Under Deep Search (`1,200 playouts`):** While Exp 5 achieved a `23.5%` draw rate (`47 draws / 200 games`) in familiar lines, it struggled to match `SAI b8c160` in subtle endgame and life-and-death variations, suggesting a representational bottleneck at `96ch`.

### Phase 6: 100% Pure Gumbel & Conservative Muon LR (`Exp 6`)
To isolate the dynamics of **100% Pure Gumbel AlphaZero** (setting `--gumbel-playouts-threshold 400` so every move uses Sequential Halving rather than falling back to PUCT) combined with our 3-personality self-play mixture (`Balance` 47%, `Offense` 26.5%, `Defense` 26.5%) and Fixup normalization, we trained `b6xc96h32` for a single `312K`-step cycle (`64 -> 96` playouts, no warm restarts):
1. **Eliminating Early Muon Divergence under Pure Gumbel:** An initial peak LR of `2.0e-2` (from the PUCT-mixed schedule) caused logit/KL explosion around `12K` steps when paired with sparse one-hot Gumbel targets. Lowering the peak LR by 5x to `4.0e-3` (`MuonAdamLrFactor: 0.25`) immediately restored monotonic convergence (`all loss: 3.9899`, `prob loss: 1.5911`) with steady `soft prob loss` (`0.3539`) and zero training collapse.
2. **Early Value Plateau & Sawtooth Self-Correction:** Value heads (`ownership: ~0.68`, `wdl: ~0.51`, `scores: ~0.085`) settled into a flat plateau by `25K` steps, while `PolicySurpriseFactor: 0.5` produced regular cycle-by-cycle sawtooth waves as novel tactical lines were digested.
3. **Color-Symmetric Inference via Zero-LCB Search:** Disabling conservative LCB penalties (`--lcb-reduction 0.0`, `--score-utility-factor 0.15`) at evaluation time resulted in symmetric performance (`13W/8D/76L` as Black vs. `16W/12D/75L` as White), with both colors remaining clearly below SAI due to the low training playout budget (`<= 96` playouts).

### Phase 7: Full Synthesis & Reaching Parity with `SAI b8c160` (`Exp 7`)
To validate the combined efficacy of the design choices developed across `Exp 1 – Exp 6`, we trained **`b6xc128h32` (`RRTRRT`, `128ch`, 4 heads, `PolicyHead: 48ch`, `ValueHead: 96ch`)** in a single `310K`-step cycle (~400K self-play games, batch size `256`) integrating Muon (`Peak LR: 3.46e-3`, scaled from Exp 6's `4.0e-3` via `4.0e-3 * sqrt(96/128)`), Fixup normalization, a 3-personality self-play mixture (`Balance` / `Offense` / `Defense`), a 2-stage Gumbel curriculum (`128 -> 256 playouts` at `100K` steps, retaining `5%` `7x7`/`8x8` boards), and neutral inference settings (`--lcb-reduction 0.0`, `--score-utility-factor 0.15`, `--use-optimistic-policy`):
1. **Loss Convergence & Statistical Parity with `SAI`:** Every training metric followed a monotonic trajectory—reaching `scores loss: 0.0540` and `wdl loss: 0.4776`—and the final model scored `76W / 57D / 67L` (`52.25%` Point Win Rate / `+16 Elo`), statistically indistinguishable from `SAI b8c160`.
2. **Compact Parity vs. Scaling Boundaries:** While `b6xc128h32` (`RRTRRT`) reached parity with `SAI b8c160`, its `30W / 42D / 128L` (`-186 Elo`) match against the massive upstream `Sayuri b12xc384nbt` (`3,592K` steps, SGD) confirmed that sample-efficient Gumbel AlphaZero on a compact trunk does not overcome a large gap in network capacity and training playout depth.

---

## 4. Practical Takeaways & Training Recipe

1. **Use `muP` Width Scaling (`sqrt(d_old / d_new)`) to Reduce Tuning Overhead:** Tune learning rates on a fast, small proxy network (`96ch`), then transfer to wider models (`128ch+`) via `LR_new = LR_old * sqrt(d_old / d_new)` (observed to transfer cleanly in our `96ch -> 128ch` runs).
2. **Terminate SWA Strictly Before the Cosine Cycle Resets:** Ensure `WarmUpSteps + LearningRateAnnealingCycle > TargetStopSteps` so post-cycle LR spikes never enter the trailing SWA averaging window.
3. **Preserve Exploration Diversity in Late Self-Play:** In games with high draw rates (9x9 Go, Chess), overly greedy late-stage self-play risks mode collapse toward passive draws. Keeping moderate opening randomness (`~0.25`) and score utility (`~0.28`) helps maintain tactical variety.
4. **Beware the Loss–Strength Gap:** A drop in self-play training loss (especially across differing data distributions or model capacities) after narrowing rules or komi can reflect *policy distribution contraction* rather than true playing strength. Always validate checkpoints via cross-engine benchmarks.

### 4.1 The "AlphaZero × Muon + Transformer" Integrated Training Recipe

Successfully combining fast orthogonalized optimizers (**Muon**) and **Transformers** with non-stationary **AlphaZero** self-play requires mitigating five structural failure modes. While individual components have not yet been isolated via single-variable ablations, the following integrated configuration produced stable, collapse-free training across `Exp 6 – Exp 8V` and `TTTT`:

| Failure Mode in RL | Design Countermeasure | Integrated Recipe Setting (`Exp 7 / 8 / TTTT`) |
| :--- | :--- | :--- |
| **1. Train / Inference Mismatch** | Eliminate running-stat drift between PyTorch training and ONNX/TensorRT self-play. | **`BatchNormMode: fixup`** (zero batch statistics) + **`SWA`** (`SwaSteps: 500`, `SwaMaxCount: 16`) to filter step-wise weight jitter. |
| **2. Attention & Logit Explosion** | Prevent large spectral updates from collapsing attention heads or exploding policy logits on sparse Gumbel targets. | **`AttnLogitPenaltyCap: 30.0`**, separate AdamW groups (**`MuonAdamLrFactor: 0.25`**), and conservative **`Peak LR: 3.46e-3`** for `128ch` Gumbel (`4.0e-3` at `96ch` via `muP` scaling; higher LRs such as `1.73e-2` were only viable in PUCT-mixed Exp 4). |
| **3. Non-Stationary Overfitting** | Match optimization steps per cycle to replay buffer throughput (`batch_size: 256`). | **`MaxStepsPerRunning: 1,500 -> 2,500`**, **`PolicySurpriseFactor: 0.5`**, and **terminate SWA strictly before the cosine cycle resets** (`WarmUpSteps + AnnealingCycle > StopSteps`). |
| **4. Mode Collapse (Draw / Single-Line)** | Maintain irreducible strategic entropy so the compact network learns general Go principles rather than narrow lines. | Split self-play workers into **3 search personalities** (`Balance` / `Offense` / `Defense` varying `cpuct`, `fpu`, and `score-utility`), keep moderate opening randomness (`~0.25`), and disable LCB (`--lcb-reduction 0.0`) at neutral evaluation. |
| **5. Cold-Start Instability (Zero-Scratch RL)** | Stabilize early gradient updates when training from random initialization before self-play targets form coherent patterns. | Always apply a **linear learning rate warmup** (`WarmUpSteps: 12,000`) followed by a **smooth cosine annealing decay** (`3.46e-3 -> 2.50e-4`). |

---

## 5. Final Reference Configuration (`Exp 7: b6xc128h32`)

* **Architecture:** 6-block Hybrid (`Res-Res-Trans-Res-Res-Trans`), `ResidualChannels: 128`, `TransformerHeads: 4` (`head_dim: 32`), `TransformerFFNChannels: 512`, `PolicyHeadChannels: 48`, `ValueHeadChannels: 96`, `FinalBlockCgroupSize: 32` (`4 x 32ch` spatial RMSNormMask), `BatchNormMode: fixup`, `Activation: silu`, `PolicyHeadType: RepLK`, `AttnLogitPenaltyCap: 30.0`
* **Optimizer & Schedule:** `Muon` (with head-split enabled in implementation; `Peak LR: 3.46e-3`, cosine decay target: `2.50e-4`, `WarmUpSteps: 12,000`, `LearningRateAnnealingCycle: 300,010` $\rightarrow$ stopped cleanly at `310,000` steps prior to cycle reset) + auxiliary AdamW (`MuonAdamLrFactor: 0.25`, effective AdamW peak LR `8.65e-4`), `BatchSize: 256`, `SwaSteps: 500`, `SwaMaxCount: 16`
* **2-Stage Gumbel Curriculum & 3-Personality Self-Play (`310K` steps / ~400K games total):**
  * **Stage 1 (`0 – 100K`):** `128 playouts` (`100% Pure Gumbel`), `80%` 9x9 + `20%` 7x7/8x8 boards
  * **Stage 2 (`100K – 310K`):** `256 playouts` (`Gumbel + PUCT` hybrid), `95%` 9x9 + `5%` 7x7/8x8 boards
  * **3-Personality Worker Mixture (all stages):** `Balance` (~47%), `Defense` (~26.5%, `cpuct-init: 0.30`, `lcb-reduction: 0.5`, `score-utility-factor: 0.08`), and `Offense` (~26.5%, `cpuct-init: 0.85`, `score-utility: 0.85`, `komi-stddev: 3.5`)
* **Recommended Neutral Evaluation Inference Flags:** `--lcb-reduction 0.0 --score-utility-factor 0.15 --cpuct-init 0.70 --use-optimistic-policy --reuse-tree`

> **For details on each experiment, see the [Experiment-by-Experiment Technical Breakdown](./docs/exp_report.md).**

---

## 6. Symmetry Fix & Single-Stage Stress Tests (`Exp 8` & `Exp 8V`)

### 6.1 Unplanned Bonus Run (`Exp 8`)

> **Note & Bug Attribution:** `Exp 7` concluded our primary roadmap. `Exp 8` was originally intended merely as a sanity check after fixing a board-symmetry augmentation bug **introduced by the author during custom `torch.onnx.export` integration (this was not a bug in upstream Sayuri)** and optimizing training throughput (`~14.5 it/s` via `UseBatchedMuonNs` / `UseForeachAuxAdam`).
> Due to an accidental configuration carryover, Stage 2 hyperparameters (`Peak LR: 3.46e-3`, `256 playouts`, `95%` 9x9) were applied from Step `0` in a single continuous `310K`-step cycle rather than a 2-stage curriculum.

<div align="center">
  <img src="./experimental_results/exp8/policy_wdl_overlay.png" alt="Exp 8 vs Exp 7 Policy and WDL Loss Overlay" width="800"/>
  <img src="./experimental_results/exp8V/policy_wdl_overlay.png" alt="Exp 8 Verification vs Exp 7 Policy and WDL Loss Overlay" width="800"/>
  <p><i>Figure: Policy (<code>prob</code>) and WDL loss trajectories comparing single-stage <code>Exp 8</code> (solid lines, symmetry-fixed) against 2-stage <code>Exp 7</code> (dashed lines).</i></p>
</div>

* **Training Dynamics & Loss Convergence (`310K` Steps):**
  * **Early Surge & Mid-Game Inflation (`0K -> 90K`):** Restoring clean 8x dihedral symmetry accelerated initial convergence (`10K–40K`), but skipping Stage 1's `7x7/8x8` curriculum caused `wdl loss` to climb to `0.5425` (`~90K`) and plateau around `0.522` (`120K–180K`) due to high-entropy *Jigo*/*half-point* self-play trajectories.
  * **Late-Stage V-Shaped Recovery (`180K -> 310K`):** As cosine LR decayed below `1.5e-3`, `wdl loss` broke through its plateau—reaching `0.4736` at `282.5K` and finishing at `310K` with `all: 3.8544`, `prob: 1.5273`, `ownership: 0.6711`, `wdl: 0.4929`, and `scores: 0.0623`.
* **200-Game Benchmark Results (`1,200` Playouts/Move, SWA Weights):**
  * **vs. `SAI b8c160` (Under Neutral Evaluation: `cpuct: 0.65, lcb: 0.0, score: 0.15`):** `74W / 55D / 71L` (`46/24/38` Black, `28/31/33` White) $\rightarrow$ **`50.75%` Point Win Rate (`+5.2 Elo`, `64.5%` Non-Loss)**.
  * **vs. `SAI b8c160` (Under Opponent-Tuned Evaluation (Optimistic): `cpuct: 0.58, lcb: 0.20, score: 0.06`):** **`83W / 41D / 76L`** (`42/21/40` Black, `41/20/36` White) $\rightarrow$ **`51.75%` Point Win Rate (`+12.2 Elo`, `62.0%` Non-Loss)**, achieving winning records across both colors.
  * **vs. Upstream `Sayuri b12xc384nbt` (Tuned Inference):** `19W / 41D / 140L` (`8/20/64` Black, `11/21/76` White) $\rightarrow$ **`19.75%` Point Win Rate (`-243 Elo`, `30.0%` Non-Loss)**.
* **Practical Takeaway:** Even in a single-stage run, the combined training pipeline (clean 8x symmetry augmentation, Muon, and 3-personality self-play) reached statistical parity with `SAI b8c160` (`+12.2 Elo` tuned / `+5.2 Elo` neutral). However, `Exp 7`'s 2-stage curriculum (`+16 Elo` vs. `SAI`, `-186 Elo` vs. `Sayuri b12xc384nbt`) retains a small, statistically unresolved `+4 to +11 Elo` edge, possibly because it establishes a stronger foundational value baseline before concentrating on 9x9 `256`-playout play.

*(Full numerical breakdowns and logs are documented in [`./docs/exp_report.md`](./docs/exp_report.md).)*

---

### 6.2 Exp 8 Verification Run & Reproducibility (`Exp 8V`)

An Exp 8 verification run (`Exp 8V`) was conducted over ~30 hours on an RTX 5060 to reach 300K steps, evaluating training dynamics, data diversity, self-play SGF analysis, SWA weight behavior near cosine annealing cycles, and benchmark results against SAI and upstream Sayuri. Complete setup configurations, build instructions, and execution commands can be found in [`./experimental_results/exp8V`](./experimental_results/exp8V).

#### Training Setup & Benchmark Highlights (~30 Hours on Single RTX 5060)
* **Training Overview:** Single RTX 5060 completed 300K steps (`batch_size: 256`) in ~30 hours using single-stage self-play and custom architectural settings.
* **Final Losses (300K):** `all: 3.8736`, `prob: 1.5106`, `wdl: 0.4959`, `ownership: 0.6856`, `scores: 0.0628`, `errors: 0.0099`.

#### Three Key Observations
* **Loss–Strength Gap (single observation):** Training loss alone did not predict match strength across our checkpoints (see Phase 5). Results for the 300K SWA model against each opponent are in the table below.
* **Self-Play SGF Analysis (3,200 Games) & 3-Personality Workers:** Self-play analysis revealed specialized behaviors among Defense, Offense, and Balance workers, helping prevent mode collapse and maintaining balanced game lengths and draw rates.
* **SWA Boundary Observation (300K vs. 310K SWA):** In a single match (details omitted), the 300K SWA model appeared stronger than the 310K version. A possible cause is stagnant weights after 305K reducing endgame sharpness, though this remains unverified.

#### 200-Game Benchmark Results (`300K SWA`, 1,200 Playouts/Move)

| Opponent (`200` Games @ `1,200` playouts) | Black (`W/D/L`) | White (`W/D/L`) | Total (`W/D/L`) | **Point Win Rate** | **Est. Elo (95% CI)** | Non-Loss (`W+D`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| vs. `SAI b8c160` (Pre-tuned: `suf 0.08, fpu 0.25`) | 34 / 20 / 40 | 30 / 26 / 50 | 64 / 46 / 90 | `43.50%` | `-45 (−89 to −4)` | `55.0%` |
| vs. `SAI b8c160` (Tuned: `suf 0.02, fpu 0.20`) | 42 / 25 / 32 | 35 / 24 / 42 | 77 / 49 / 74 | `50.75%` | `+5 (−37 to +48)` | `63.0%` |
| vs. Upstream `Sayuri b12xc384nbt` (Tuned) | 11 / 26 / 67 | 7 / 20 / 69 | 18 / 46 / 136 | `20.50%` | `-236 (−288 to −191)` | `32.0%` |

> **CIs:** Normal approximation on per-game score (`win=1, draw=0.5, loss=0`), then converted to Elo. With 200 games the half-width is roughly `±40 Elo` near parity.
> **Evaluation caveat:** The "Pre-tuned" and "Tuned" rows differ only in inference parameters tuned against the same opponent used for reporting, so "Tuned" is optimistic. The neutral-inference results in Section 6.1 are the fairer comparison.

#### Reproducibility: Environment & Run Steps
* **Tested Environment:**
  * OS: Ubuntu 24.04.5 LTS
  * GPU: NVIDIA GeForce RTX 5060 (Driver Version: 595.99.02)
  * CUDA: 12.8 (Runtime; driver-reported CUDA version may vary)
  * TensorRT: 10.13.2

```bash
cd <path-to-sayuri-repo>/
cp -r bash selfplay-course
cd selfplay-course
bash simple-Multi-Config.sh
touch kill.txt  # Graceful stop signal file monitored by the training loop
```

#### Tuned Inference / Benchmark Command (`300K SWA`, 1,200 Playouts, Chinese Rules)
```bash
./sayuri -t 10 -b 5 \
  -w ./experimental_results/exp8V/sayuri-b6xc128-s300000-c384000-w71515-swa.onnx \
  --use-optimistic-policy --scoring-rule area -p 1200 --reuse-tree \
  --cpuct-init 1.1 --lcb-reduction 0.30 --score-utility-factor 0.02 --fpu-reduction 0.2
```

---

## 7. Architecture Generalization: Pure Attention Trunk (`b4xc128h16` / `TTTT`)

While `Exp 1 – Exp 8` demonstrated that a Hybrid ResNet-Transformer (`RRTRRT`) can match `SAI b8c160`, a key architectural question remained: **does our Muon + Gumbel AlphaZero recipe depend on convolutional residual blocks in the trunk to learn spatial board geometry from scratch?**

To test this, we removed all convolutional residual blocks from the trunk and trained a **4-block Pure Attention Trunk (`b4xc128h16`, `TTTT`, 8 heads, `head_dim: 16`, `silu`, `fixup`, `FinalBlockCgroupSize: 32`)** for `300K` steps.
We applied the training hyperparameters from [Section 4.1](#41-the-alphazero--muon--transformer-integrated-training-recipe) **without hyperparameter retuning** and used **standard un-split Muon (`UseHeadSplitMuon: false`)**. *(Note: While the trunk contains zero ResNet blocks, lightweight depthwise convolutions inside the Transformer FFN (`TransformerFFNDepthwiseConv: true`) and the `RepLK` policy head remain active per our default configuration.)*

<div align="center">
  <img src="./experimental_results/pure_transformer/policy_wdl_overlay.png" alt="Pure Attention Trunk b4xc128h16 vs Exp 7 Policy and WDL Loss Overlay" width="800"/>
  <p><i>Figure: Policy (<code>prob</code>) and WDL loss trajectories comparing single-stage Pure Attention Trunk <code>b4xc128h16</code> (solid lines) against 2-stage hybrid <code>Exp 7</code> (dashed lines).</i></p>
</div>

* **Key Takeaway — Convolutional Residual Trunks Are Not Required:** Without introducing new stabilization tricks or retuning learning rates, the 4-block attention trunk trained smoothly across all 8 heads using standard un-split Muon (`UseHeadSplitMuon: false`). It converged cleanly (`wdl loss: 0.4536`, though cross-architecture loss values are not directly comparable due to differing capacity and playout distributions), reached statistical parity with `SAI b8c160` (`54.00%` Point Win Rate / `+28 Elo`, `65.5%` non-loss under opponent-tuned inference), and performed comparably to the 6-block hybrid runs against upstream `Sayuri b12xc384nbt` (`-203 Elo`). *(As with `Exp 1–8`, this reflects a single training run without multi-seed variance estimates or an SGD/Adam control.)*
* **Training Dynamics (`300K` Steps):**
  * Following the established recipe out of the box produced smooth, collapse-free convergence, finishing at `300K` steps with `all: 3.7918`, `prob: 1.5103`, `ownership: 0.6757`, **`wdl: 0.4536`**, and `scores: 0.0635`.
  * While `prob loss` (`1.5103`) remained slightly higher than in `Exp 7`, `wdl loss` dropped steadily in the final annealing phase to **`0.4536`**.
* **200-Game Benchmark Results (`300K SWA`, `1,200` Playouts/Move):**
  * **Evaluation Inference Flags:** `--cpuct-init 1.1 --lcb-reduction 0.30 --score-utility-factor 0.02 --fpu-reduction 0.2 --use-optimistic-policy --reuse-tree` (matching `Exp 8V` tuned inference)

| Opponent (`200` Games @ `1,200` playouts) | Black (`W/D/L`) | White (`W/D/L`) | Total (`W/D/L`) | **Point Win Rate** | **Est. Elo (95% CI)** | Non-Loss (`W+D`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **vs. `SAI b8c160`** | `49 / 25 / 28` (`60.29%`) | `36 / 21 / 41` (`47.45%`) | **`85 / 46 / 69`** | **`54.00%`** | **`+28 (−14 to +71)`** | **`65.5%`** |
| **vs. Upstream `Sayuri b12xc384nbt`** | `17 / 18 / 67` (`25.49%`) | `11 / 21 / 66` (`21.94%`) | **`28 / 39 / 133`** | **`23.75%`** | **`-203 (−255 to −157)`** | **`33.5%`** |

> **Evaluation Caveat (Inference Settings Comparison):** Consistent with the evaluation caveat noted in Section 6.2, these matches were evaluated using the `Exp 8V` **tuned** search parameters (`--cpuct-init 1.1 --lcb-reduction 0.30 --score-utility-factor 0.02 --fpu-reduction 0.2`), whereas `Exp 7` was evaluated under **neutral** search parameters (`--cpuct-init 0.70 --lcb-reduction 0.0 --score-utility-factor 0.15`). Therefore, direct Elo comparisons between `Exp 7` (`52.25%` / `+16 Elo`) and `b4xc128h16` (`54.00%` / `+28 Elo`) are confounded by differing MCTS inference settings; an apples-to-apples re-evaluation under identical neutral inference flags is listed in our Future Work.

### 7.1 Head-Split Muon Ablation (`UseHeadSplitMuon: true` vs. `false`)

<div align="center">
  <img src="./experimental_results/head_split_muon/policy_wdl_overlay.png" alt="Head-Split vs Un-Split Muon Policy and WDL Loss Comparison" width="800"/>
  <p><i>Figure: Policy (<code>prob</code>) and WDL loss trajectories comparing Head-Split Muon (<code>Exp B</code>, solid lines, <code>UseHeadSplitMuon: true</code>) against Un-Split Muon (<code>Exp A</code>, dashed lines, <code>UseHeadSplitMuon: false</code>) on the 4-block Pure Attention Trunk (<code>b4xc128h16</code>).</i></p>
</div>

To isolate the effect of per-head orthogonalization (`UseHeadSplitMuon`) in compact attention models (`8 heads × 16 head_dim`), we trained a second `b4xc128h16` (`TTTT`) model with **`UseHeadSplitMuon: true`** (`Exp B`) on the same single RTX 5060 GPU while keeping all other architectural, training (`UseBatchedMuonNs: true`), and inference settings identical to the un-split baseline (`Exp A`, `UseHeadSplitMuon: false`). *(As with `Exp 1–8V`, both variants reflect single training runs without multi-seed variance estimates.)*

* **Training Dynamics & Throughput (`300K` Steps, Single RTX 5060):**
  * **Wall-Clock Runtime (`~60.5h` vs. `~64.5h`, `-6.2%`):** Both `TTTT` runs required roughly twice the wall-clock time of `Exp 8V` (`~30h` for `b6xc128h32`) likely due to the higher computational cost of 4-layer pure attention self-play. Within `TTTT`, `Exp B` finished ~4 hours faster than `Exp A`; because these wall-clock figures include online self-play generation from single runs, the ~6% difference may partly reflect run-to-run search variance rather than kernel speed alone.
  * **Mid-Training Value Rebound & Late Convergence:** While `wdl loss` exhibited a higher mid-training rebound (`40K–180K`, peaking at `0.5398` around `95.5K`—one possible explanation being self-play shifting across different opening regimes), it converged smoothly during late cosine annealing, finishing at `300K` with **`all: 3.7709`**, **`prob: 1.4908`**, `ownership: 0.6783`, `wdl: 0.4630`, and **`scores: 0.0617`** (compared to `Exp A`'s `all: 3.7918`, `prob: 1.5103`, `ownership: 0.6757`, `wdl: 0.4536`, and `scores: 0.0635`).
* **200-Game Benchmark Results (`300K SWA`, `1,200` Playouts/Move):**
  To evaluate models independently of `SAI`-tuned MCTS settings (`Tuned`: `--cpuct-init 1.1 --lcb-reduction 0.30 --score-utility-factor 0.02 --fpu-reduction 0.2`), additional evaluations were run using a `Standard` profile (`--cpuct-init 0.70 --lcb-reduction 0.30 --score-utility-factor 0.15 --fpu-reduction 0.0`):

| Matchup (`200` Games @ `1,200` playouts) | Inference Profile | Black (`W/D/L`) | White (`W/D/L`) | Total (`W/D/L`) | **Point Win Rate** | **Est. Elo (95% CI)** | Non-Loss (`W+D`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TTTT (Head-Split)` vs. `SAI b8c160`** | **Standard** (`cpuct 0.70, suf 0.15, fpu 0.0`) | `44 / 25 / 38` (`52.80%`) | `30 / 29 / 34` (`47.85%`) | **`74 / 54 / 72`** | **`50.50%`** | **`+3 (−39 to +46)`** | **`64.0%`** |
| **`TTTT (Head-Split)` vs. `SAI b8c160`** | **Tuned** (`cpuct 1.1, suf 0.02, fpu 0.2`) | `40 / 23 / 31` (`54.79%`) | `47 / 26 / 33` (`56.60%`) | **`87 / 49 / 64`** | **`55.75%`** | **`+40 (−2 to +83)`** | **`68.0%`** |
| **`TTTT (Head-Split)` vs. `Sayuri b12xc384nbt`** | **Tuned** (`cpuct 1.1, suf 0.02, fpu 0.2`) | `25 / 21 / 58` (`34.13%`) | `21 / 16 / 59` (`30.21%`) | **`46 / 37 / 117`** | **`32.25%`** | **`-129 (−177 to −85)`** | **`41.5%`** |
| **`TTTT (Head-Split)` vs. `TTTT (Un-split)`** | **Both Tuned** (`cpuct 1.1, suf 0.02, fpu 0.2`) | `29 / 29 / 41` (`43.94%`) | `26 / 32 / 43` (`41.58%`) | **`55 / 61 / 84`** | **`42.75%`** | **`-51 (−92 to −11)`** | **`58.0%`** |
| **`TTTT (Head-Split)` vs. `TTTT (Un-split)`** | **Asymmetric** (`Exp B`: Standard / `Exp A`: Tuned) | `35 / 18 / 47` (`44.00%`) | `31 / 25 / 44` (`43.50%`) | **`66 / 43 / 91`** | **`43.75%`** | **`-44 (−88 to −1)`** | **`54.5%`** |
| **`TTTT (Head-Split)` vs. `TTTT (Un-split)`** | **Both Standard** (`cpuct 0.70, suf 0.15, fpu 0.0`) | `37 / 25 / 34` (`51.56%`) | `32 / 37 / 35` (`48.56%`) | **`69 / 62 / 69`** | **`50.00%`** | **`0 (−40 to +40)`** | **`65.5%`** |

* **Key Observation — Inference Sensitivity & Resolution of Non-Transitivity:**
  * **Parity Without Opponent-Specific Tuning:** Standard inference confirms `TTTT (Head-Split)` reaches parity with `SAI b8c160` (`74W / 54D / 72L`, `50.50%` / `+3 Elo`), showing performance does not depend exclusively on tuned flags (though `Tuned` settings added `~+37 Elo`, largely improving White's score).
  * **Head-to-Head Parity & Inference Interaction:** While `Tuned` flags showed `TTTT (Head-Split)` trailing `TTTT (Un-split)` (`−51 Elo`), standardizing both models eliminated the gap (`69W / 62D / 69L`, `50.00%` / `0 Elo`). This indicates the previous discrepancy stemmed from asymmetric interactions with `SAI`-oriented tuning (`cpuct 1.1, suf 0.02, fpu 0.2`).


---

## 8. Limitations & Future Work

### 8.1 Current Limitations
* **Statistical power:** 200-game matches give `±~40 Elo` (95% CI) near parity. Differences below that threshold should not be interpreted as definitive rankings.
* **Single run per configuration:** No multiple random seeds were run; run-to-run variance is unknown.
* **Confounded comparisons:** `Exp 4` vs. `Exp 5` differ in both network width and data distribution, and `Exp 7` vs. `TTTT (Head-Split)` differ in MCTS inference flags, block depth, head count, curriculum schedule (2-stage vs. single-stage), and training steps (`310K` vs. `300K`), while `TTTT (Un-split)` additionally differs in `UseHeadSplitMuon`.
* **No optimizer ablation:** All experimental runs (`Exp 1–8V` and `TTTT`) used Muon; no equal-budget SGD or AdamW control run was conducted.
* **Scope:** 9x9 Go from scratch only (see Scope & Architectural Caveats in Section 1).

### 8.2 Future Work & Open TODOs
1. **Zero-LCB Neutral-Inference Re-Evaluation of `TTTT` (`b4xc128h16`):** While `TTTT (Head-Split)` has been verified at parity under standard inference (`--cpuct-init 0.70 --lcb-reduction 0.30 --score-utility-factor 0.15 --fpu-reduction 0.0`, `50.50%` / `+3 Elo`), evaluating both `TTTT` variants under `Exp 7`'s zero-LCB neutral flags (`--lcb-reduction 0.0`) remains for a strictly unconfounded cross-architecture comparison.
2. **Variance-Normalized Muon (`NorMuon`):** Evaluate `use_normuon=True` (disabled by default in `Exp 1–8`), which applies neuron-wise second-moment normalization analogous to the variance-braking mechanisms discussed in community RL optimizer field notes—testing both un-split attention projections and Muon with `normuon_eps=1e-6`.
3. **Neuron-Death Prevention via `Aurora`:** Benchmark the `Aurora+AdamW` optimizer (`"Optimizer": "Aurora"`, whereas all experimental runs here used `"Muon"`) to assess whether adaptive neuron-death mitigation improves late-stage representational capacity.
4. **Late-Stage Orthogonalization Relaxation (`ns_steps` Decay):** In all experiments here, Newton-Schulz iterations were fixed at `ns_steps = 5`. Reducing `ns_steps` to `2` or `1` exclusively during the final annealing phase may alleviate over-orthogonalization ("parking") and sharpen endgame policy convergence.
5. **Strict Component-Wise Ablation Studies:** Isolate the individual Elo contributions of Fixup normalization, FFN depthwise convolutions / RepLK policy heads, and the 3-personality self-play mixture through controlled single-variable ablations.
6. **Automated Curriculum Switching:** Replace manual step-based stage transitions (`Stage 1 -> Stage 2`) with an automated scheduler that monitors `prob loss` convergence and `wdl loss` rebound saturation in `training.log` to trigger phase transitions hands-free.

---

## 9. Final Project Conclusions

Across all experimental runs (`Exp 1 – Exp 8V` and `Pure Attention Trunk`), we summarize four main takeaways:
1. **Data Diversity Stabilizes Fast-Optimizer RL:** Mixing distinct MCTS search personalities (`Balance`, `Offense`, `Defense`), retaining multi-rule and multi-board-size queries (`5%` `7x7`/`8x8` in late stages), and preserving opening randomness helped prevent Muon's large spectral updates from collapsing into narrow local optima.
2. **Recipe Transfer from Hybrid to Pure Attention Trunk:** The stabilization recipe established on our hybrid trunk transferred—without hyperparameter retuning and using standard un-split Muon—to a 4-block Pure Attention Trunk (`b4xc128h16`), matching `SAI b8c160` in point win rate under both un-split and head-split Muon without convolutional residual blocks in the trunk (with mixed head-to-head vs. external trade-offs; see [Section 7.1](#71-head-split-muon-ablation-useheadsplitmuon-true-vs-false)).
3. **Peak Playing Strength Requires Proportional Model Scale & Search Depth:** While our integrated training recipe enabled compact models (`b6xc128h32` and `b4xc128h16`) to reach statistical parity with `SAI b8c160`, breaking into the tier of heavily scaled architectures (`b12xc384nbt`) fundamentally requires scaling network width/depth and deep self-play search budgets.
4. **Practical Single-GPU Research Velocity is Viable (System-Level):** Using this combined pipeline, compact architectures reached `SAI`-level parity on a single GPU in **~400,000 self-play games and `300K–310K` training steps** (though isolating Muon's individual contribution to sample efficiency remains future work).

---

## 10. Speculative Analogies: Diversity Preservation Beyond Go

> *This section is interpretive. The experiments above are single-run 9x9 Go results; the parallels to recommender systems and data pipelines are structural analogies, not empirical findings.*

Beyond board game AI, the training dynamics observed in `Exp 1 – Exp 6` offer an intuitive metaphor for how modern **big data** and real-world machine learning pipelines are curated and optimized. In our runs, preserving **irreducible data diversity** appeared to separate broader out-of-distribution resilience (`Exp 4`) from narrow draw collapse (`Exp 3.5`, `Exp 5`):

1. **Beware the "Loss–Strength Gap" (Distribution Contraction & Echo Chambers):**
   In `Exp 5`, narrowing the self-play rule/komi distribution coincided with our lowest hybrid training loss (`3.8088`), yet playing strength remained well below `Exp 4` (`-162 Elo`), suggesting the network was imitating a narrower, self-reinforcing data distribution. By analogy (rather than as an empirical finding of this study), optimizing recommendation engines or automated data pipelines solely for narrow in-distribution metrics risks creating **echo chambers and filter bubbles**, reinforcing majority patterns while starving future training cycles of diverse edge cases.
2. **Do Not Discard "Outliers" as Noise—Preserve Exploratory Entropy:**
   Exploratory parameters in self-play (`Exp 4` and `Exp 6`) helped avoid the draw overfitting and late-stage performance drops seen in `Exp 3.5`. Analogously, stripping away statistical outliers or minority behaviors in big data preprocessing risks discarding edge-case signals valuable for out-of-distribution robustness.
3. **Treat Datasets as Biased Environments, Not Objective Truth:**
   Just as RL agents can overfit to early self-play trajectories, models trained uncritically on convenience-sampled or survivorship-biased datasets may amplify historical skews, making out-of-distribution evaluation an essential safeguard.

---

## 11. Requirements, Build & Configuration Reference

### Requirements
* **C++ Engine:** ONNX Runtime (verified with `onnxruntime-linux-x64-1.25.1`) and TensorRT
* **Python Training Environment:** `pip install onnxruntime-gpu onnx onnxscript`
* **Configuration Files:** Modified `selfplay-setting.json` and `selfplay-config.txt` (refer to [`./experimental_results`](./experimental_results) for exact configs used in each experiment)

### Build & Example Execution
```bash
cmake .. -DBLAS_BACKEND=TENSORRT -DUSE_ZLIB=1 -DSPECIFIC_BOARD_SIZE=9 -DBOARD_SIZE=9 -DONNX_ROOT_DIR=~/Downloads/onnxruntime-linux-x64-1.25.1
cmake --build .
```

### Windows Quick Start (Sabaki / GoGui)

1. **Download Binary & Model:**
   * Download the Windows `.zip` matching your environment (`trt10.13-cuda12.9` or `trt11.3-cuda13.4`) from **[Releases](../../releases)** and extract it.
   * Download a trained `*-swa.onnx` weight file from [`./experimental_results`](./experimental_results) (e.g., `exp7` for best all-around balance, or `head_split_muon` for the Pure Attention `TTTT` model).
2. **Register in Sabaki:**
   * Open [Sabaki](https://github.com/SabakiHQ/Sabaki) and navigate to **`Engines` → `Manage Engines...` → `Add`**.
   * Set **Path** to the extracted `sayuri.exe` (or `sayuri9x9.exe`).
   * Set **Arguments** (example using `Exp 7` neutral settings):
     ```text
     -t 8 -b 4 -w <path-to-model-swa.onnx> --use-optimistic-policy --scoring-rule area -p 1200 --reuse-tree --lcb-reduction 0.0 --score-utility-factor 0.15 --cpuct-init 0.70
     ```
3. **Play 9x9 Go:**
   * Create a new game (`File` → `New...`) with **Board Size `9 × 9`** and **Komi `7.0`**. *(Note: The first move may take ~10–30 seconds while TensorRT compiles and caches the execution engine.)*

# Example neutral-inference run (see Section 6.2 for opponent-tuned flags)
./sayuri -t 10 -b 5 \
  -w ./experimental_results/exp8V/sayuri-b6xc128-s300000-c384000-w71515-swa.onnx \
  --use-optimistic-policy --scoring-rule area -p 1200 --reuse-tree \
  --lcb-reduction 0.0 --score-utility-factor 0.15 --cpuct-init 0.70
```

### Configuration Changes (`selfplay-setting.json`)

<details>
<summary><b>Click to expand added & removed parameters in <code>selfplay-setting.json</code></b></summary>

#### Added Configuration Definitions (`selfplay-setting.json`)

```jsonc
  "NeuralNetwork" : {
    "ReductionInput": false,              // (default) Train using minimal local input features? (true|false)
    "FFNExpansionRatio": 1.5,             // (default) Multiplier for output channels of the convolution immediately following DepthwiseConv in MixerBlock
    "TransformerDropRate": 0.0,           // (default) Dropout rate used in TransformerAttentionBlock
    "BatchNormMode": "renorm",            // (default) Batch normalization mode ("renorm"|"norm"|"fixup"); RMSNorm is fixed inside TransformerAttentionBlock
    "PreActivation": false,               // (default) Apply batch norm and activation before convolution? (true|false); PreNorm is fixed in TransformerAttentionBlock
    "FinalBlockCgroupSize": null,         // (default) If specified, applies grouped RMSNorm using this group size at the end of the trunk
    "AttentionQKNorm": true,              // (default) Apply per-head RMSNorm on Q and K before the attention dot product (true|false)
    "TransformerHeads": 3,                // (default) Number of parallel query heads in Multi-Head Attention
    "TransformerKVHeads": 3,              // (default) Number of key/value heads for Grouped-Query Attention (GQA)
    "AttentionQueryHeadDim": null,        // (default: ResidualChannels / TransformerHeads) Query dimension per head (recommended: 64)
    "AttentionValueHeadDim": null,        // (default: ResidualChannels / TransformerHeads) Value dimension per head (recommended: 64)
    "LearnedRoPECastToInputDtype": true,  // (default) Under AMP, cast small cos/sin rotation tables to input dtype before Q/K rotation (trig tables stay FP32)
    "TransformerFFNRatio": 4,             // (default) Expansion factor for the FFN hidden channels inside TransformerAttentionBlock
    "UseSwiGLU": true,                    // (default) Use SwiGLU activation in TransformerAttentionBlock FFN (if false, uses "Activation")
    "TransformerFFNDepthwiseConv": true,  // (default) Include DepthwiseConv inside the TransformerAttentionBlock FFN (true|false)
    "FusedQKVProj": false,                // (default) Compute Q/K/V (and SwiGLU input/gate) projections as single GEMMs over concatenated weights
    "FusedSwigluKernel": false,           // (default) Under fp16/bf16 autocast on CUDA, use fused Triton dual-GEMM kernel in katago.train.fused_swiglu
    "FusedRoPEBackward": false,           // (default) On CUDA with learnable RoPE and FusedQKVProj, apply Triton fused RoPE forward/backward kernels
    "UseTAB": false,                      // (default) Enable Topological Attention Bias (true|false)
    "TABD1": 16,                          // (default) Output channels for TAB first layer
    "TABD2": 16,                          // (default) Output channels for TAB second layer
    "TABCZ": 32,                          // (default) Number of complex channels assigned to each frequency
    "TABNumTemplates": 32,                // (default) Number of TAB spatial templates
    "TABNumFreqs": 8,                     // (default) Number of learnable 2D RoPE (rotational position embedding) frequencies
    "TABNumBlocks": 3,                    // (default) Number of TAB blocks
    "TABDilation": 3,                     // (default) Dilation factor for conv2d in TAB
    "UseFlexAttention": false,            // (default) Use PyTorch FlexAttention (true|false)
    "AttnLogitPenaltyCap": null,          // (default) Penalize attention layers whose per-head logit upper bound exceeds this cap (null = disabled)
    "AttnLogitPenaltyCoeff": 1e-3,        // (default) Loss coefficient for the attention logit bound penalty
    "AttnLogitPenaltyBatchFrac": 1.0,     // (default) Fraction of each batch used to compute the attention logit penalty
    "UseHeadSplitMuon" : true             // (default) Enable head-split orthogonalization in Muon (true|false; ablated in Section 7.1)
  },
  "Train" : {
    "Optimizer": "SGD",                   // (default) Optimizer choice ("SGD"|"Adam"|"Muon"|"Aurora")
    "LearningRateSchedule": [[0, 0.2]],   // (default) [start_step, initial_lr, optional_final_lr]
    "LearningRateAnnealingCycle": 500000, // (default) Cosine annealing cycle length in steps
    "HeadLrFactor": 0.5,                  // (default) LR multiplier for output policy head weights
    "ValueLrFactor": 0.5,                 // (default) LR multiplier for output value head weights
    "NoregLrFactor": 1.0,                 // (default) LR multiplier for non-regularized parameters (biases, norms)
    "ValueNoregLrFactor": 1.0,            // (default) LR multiplier for value head non-regularized parameters
    "MuonAdamLrFactor": 2.5,              // (default) LR multiplier for Muon-ineligible (AdamW) parameter groups (set to 0.25 in our runs)
    "InputWdFactor": 1.0,                 // (default) Extra weight decay multiplier for input layer
    "NormalWdFactor": 1.0,                // (default) Extra weight decay multiplier for standard layers
    "NormalAttnWdFactor": 1.0,            // (default) Extra weight decay multiplier for attention layers
    "ExportONNX": false,                  // (default) Export trained model using torch.onnx.export (true|false)
    "UseDynamo": true,                    // (default) Use TorchDynamo backend during ONNX export (true|false)
    "UseCompile": false,                  // (default) Enable torch.compile during training (true|false)
    "UseBatchedMuonNs": true,             // (default) Batch Muon updates of identical matrix shapes into compiled Newton-Schulz iterations
    "UseForeachAuxAdam": true,            // (default) Use torch._foreach multi-tensor kernels for auxiliary AdamW parameter groups
    "MuonNsBatchSize": 32,                // (default) Maximum batch size for batched Newton-Schulz iterations
    "WdFloorFraction": 0.5,               // (default) Minimum RMS floor fraction (relative to init RMS) below which channels are exempt from weight decay
    "WdlLossScale": 1.0,                  // (default) Scaling factor for WDL loss
    "ScoresLossScale": 150.0,             // (default) Scaling factor for score distribution loss
    "GnormClipScale": 1.0                 // (default) Multiplier relative to the default gradient norm clipping threshold
  }
```

#### Removed Configuration Definitions (`selfplay-setting.json`)

```jsonc
  "Train" : {
    "RenormMaxR": 1, // Removed (superseded by BatchNormMode: "fixup" / "norm")
    "RenormMaxD": 0  // Removed (superseded by BatchNormMode: "fixup" / "norm")
  }
```

</details>

---

## Acknowledgments

Special thanks to the authors of Sayuri, Muon, SAI, and KataGo for their foundational open-source work.
Note on AI Tools: Google AI was utilized as a research and engineering assistant during this project for debugging, experimental log analysis, and drafting documentation. All experimental designs, implementations, and benchmark evaluations were verified by the author.

## Original Sayuri Documentation & Upstream Reference

This project is an experimental research fork built on top of **[CGLemon/Sayuri](https://github.com/CGLemon/Sayuri.git)**.  
For general GTP usage, GUI integration (Sabaki / GoGui), standard compilation guides, and upstream pretrained weights, please refer to the original repository:

* **Upstream Repository:** [https://github.com/CGLemon/Sayuri.git](https://github.com/CGLemon/Sayuri.git)
* **Build Instructions:** [`./docs/COMPILE.md`](./docs/COMPILE.md)
* **GTP Analyze Commands:** [`./docs/ANALYZE.md`](./docs/ANALYZE.md)
* **Self-Play Loop Guide:** [`./bash/README.md`](./bash/README.md)
* **License:** Released under **GPLv3** (consistent with upstream Sayuri; see `LICENSE` and third-party headers in the repository).
