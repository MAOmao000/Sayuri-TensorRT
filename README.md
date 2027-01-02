<div id="sayuri-art" align="center">
    <br/>
    <img src="./img/sayuri-art.PNG" alt="Sayuri Art" width="768"/>
    <h3>Sayuri — Muon × AlphaZero</h3>
</div>

# Evaluation of Transformer Block Placement

This repository documents a controlled single-GPU comparative evaluation of training efficiency and playing strength (9x9 Go, Chinese rules, Komi 7.0) when placing identical Transformer blocks at different positions and ratios within the network trunk, built on top of the open-source Go AI engine **[Sayuri](https://github.com/CGLemon/Sayuri.git)**.

> **📌 Engine Versions & Changelog:**
> * **Sayuri-TensorRT version used in prior experiments (`v1` archive):** `v11.0.0`
> * **Sayuri-TensorRT version used in the current evaluation:** `v12.0.0`
>
> **Key Changes from `v11.0.0` to `v12.0.0`:**
> * Fixed spatial mask bug during dihedral symmetry augmentation (`torch_symmetry`) on padded board sizes (`7x7` / `8x8`)
> * Added FP16 inference support
> * Eliminated graph breaks when exporting models from PyTorch to ONNX
> * Added TensorRT Timing Cache support during self-play
> * Added fixed random seed support
>
> *(Note: Exploratory experiments conducted under `v11.0.0` are preserved in **[`ARCHIVE_V1.md`](./ARCHIVE_V1.md)**.)*

> **📦 Precompiled Windows Binaries & Trained Weights:**
> Precompiled **9x9-specialized Windows (`x64`) TensorRT binaries** (`CUDA 12.9 / TRT 10.13` and `CUDA 13.4 / TRT 11.3`) are available on the **[GitHub Releases](../../releases)** page.  
> For **Linux** or custom builds, see [Section 4: Requirements, Build & Quick Start](#4-requirements-build--quick-start).

---

## 🧭 Quick Navigation

* **[1. Common Experimental Setup & Model Specs](#1-common-experimental-setup--model-specs)** — Unified network and training hyperparameters across all models
* **[2. Evaluated Topologies & Training Results (`TTTT` / `RRTRRT` / `RRRRTT`)](#2-evaluated-topologies--training-results-tttt--rrtrrt--rrrrtt)** — Trunk placement specs, training curves, and `300K`-step losses
* **[3. Benchmark Match Results (200-Game Evaluation)](#3-benchmark-match-results-200-game-evaluation)** — Head-to-head results vs. `SAI` and upstream `Sayuri` under identical MCTS flags
* **[Key Findings & Takeaways](#key-findings--takeaways)** — Analysis of Policy/WDL loss trade-offs and playing strength
* **[4. Requirements, Build & Quick Start](#4-requirements-build--quick-start)** — Compilation, Sabaki setup, and inference flags
* **[Parameter Reference (`bash/CONFIG.md`)](./bash/CONFIG.md)** — Complete documentation for `selfplay-setting.json` & `selfplay-config.txt`
* **[Legacy Research Archive (`ARCHIVE_V1.md`)](./ARCHIVE_V1.md)** — Full history of `v11.0.0` experiments

---

## 1. Common Experimental Setup & Model Specs

To isolate the impact of **block placement**, all evaluated models share identical Transformer block specifications, output heads, and training hyperparameters.

### Common Network Architecture
* **Base Configuration:** `MaxBoardSize: 9`, `Activation: "silu"`, `BatchNormMode: "fixup"`, `PreActivation: true`, `FinalBlockCgroupSize: 32`
* **Transformer Block Specs (Identical Across All Models):**
  * **Trunk Base Width:** `ResidualChannels: 128` (`TTTT` uses 4 Transformer blocks; hybrids use 4 Residual blocks + 2 Transformer blocks)
  * **Attention Heads:** `4` (`TransformerHeads: 4`, `TransformerKVHeads: 4`)
  * **Head Dimension:** `32` (`AttentionQueryHeadDim: 32`, `AttentionValueHeadDim: 32`)
  * **FFN:** `512` channels (`TransformerFFNRatio: 4`, SwiGLU)
  * **TransformerFFNDepthwiseConv:** Enabled (`true`, `3x3` Depthwise Conv)
  * **FlexAttention:** Disabled (`UseFlexAttention: false`; uses standard SDPA + custom Triton fused kernels such as `FusedQKVProj` / `FusedRoPEBackward`, bypassing the standard SwiGLU kernel when Depthwise Conv is active)
  * **Logit Stabilization:** `AttnLogitPenaltyCap: 30.0`, `AttentionQKNorm: true`
* **Output Heads:** `PolicyHeadType: "RepLK"` (`48ch`), `ValueHeadChannels: 96`

### Common Training & Self-Play Setup (Single RTX 5060)
* **Optimizer:** `Muon` (`use_polar_express=True`, `MuonNsSteps: 4`, `UseHeadSplitMuon: false`, `MuonAdamLrFactor: 0.25`)
* **Learning Rate Schedule:** `BatchSize: 256`, `WarmUpSteps: 12000`, `Peak LR: 3.46e-3` → `2.5e-4` (cosine annealing, `LearningRateAnnealingCycle: 300010`), `300,000` total steps
* **Stochastic Weight Averaging (SWA):** `SwaSteps: 500`, `SwaMaxCount: 16`
* **Self-Play:** Generates `~3,200` games per `2,500` training steps (`256` playouts with Gumbel-Top-k Sequential Halving) across a 3-personality mixture: Balance (`~47%`), Offense (`~26.5%`), and Defense (`~26.5%`)

---

## 2. Evaluated Topologies & Training Results (`TTTT` / `RRTRRT` / `RRRRTT`)

| Topology | Trunk Stack (`Stack`) | 300K Runtime | `all loss` | `prob loss` | `wdl loss` | `ownership` | `scores` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TTTT`** | `T - T - T - T` (4 layers) | ~56 hours | `3.6957` | `1.5081` | `0.4104` | `0.6652` | `0.0583` |
| **`RRTRRT`** | `R - R - T - R - R - T` (6 layers) | ~53 hours | `3.6917` | `1.4261` | `0.4754` | `0.6695` | `0.0610` |
| **`RRRRTT`** | `R - R - R - R - T - T` (6 layers) | ~53 hours | `3.6893` | `1.4372` | `0.4700` | `0.6592` | `0.0644` |

*(Note: `R` = `ResidualBlock` (128ch), `T` = `TransformerBlock` (128ch / 4h × 32d). All loss values are recorded at `300,000` training steps.)*

### Training Curves (`Policy Loss` & `WDL Loss`)

<div align="center">
  <img src="./evaluation_results/model1/policy_wdl_overlay.png" alt="Policy & WDL Loss Comparison" width="768"/>
</div>

* **Policy (`prob`) Loss:** While `TTTT` drops slightly faster before `75K` steps, both residual-hybrid topologies (`RRTRRT` and `RRRRTT`) overtake it past `~100K` steps and continue steadily decreasing down to `~1.43` at `300K` steps (vs. `~1.51` for `TTTT`).
* **WDL Loss:** Conversely, `TTTT` maintains a substantially lower WDL loss (`~0.41` vs. `~0.47–0.48` for the hybrid models) throughout training, reflecting stronger value-head fitting on self-play targets.

---

## 3. Benchmark Match Results (200-Game Evaluation)

All `300K SWA` models are evaluated over `200` games (Chinese rules, Komi 7.0, `1,200` playouts/move) against each opponent using the following **unified inference arguments**:

```text
--use-optimistic-policy --cpuct-init 1.1 --lcb-reduction 0.3 --score-utility-factor 0.02 --fpu-reduction 0.2
```

### vs. `SAI b8c160` (200 Games @ 1,200 playouts)

| Model | Black (`W/D/L`) | White (`W/D/L`) | Total (`W/D/L`) | **Point Win Rate** | **Est. Elo (95% CI)** | Non-Loss (`W+D`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TTTT`** | `36 / 11 / 52` | `28 / 15 / 58` | **`64 / 26 / 110`** | **`38.50%`** | **`-81.4 (±46.0)`** | **`45.0%`** |
| **`RRTRRT`** | `47 / 17 / 45` | `32 / 27 / 32` | **`79 / 44 / 77`** | **`50.50%`** | **`+3.5 (±42.5)`** | **`61.5%`** |
| **`RRRRTT`** | `45 / 20 / 34` | `29 / 33 / 39` | **`74 / 53 / 73`** | **`50.25%`** | **`+1.7 (±41.3)`** | **`63.5%`** |

### vs. Upstream `Sayuri b12xc384nbt` (200 Games @ 1,200 playouts)

| Model | Black (`W/D/L`) | White (`W/D/L`) | Total (`W/D/L`) | **Point Win Rate** | **Est. Elo (95% CI)** | Non-Loss (`W+D`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TTTT`** | `8 / 15 / 83` | `9 / 13 / 72` | **`17 / 28 / 155`** | **`15.50%`** | **`-294.6 (±56.9)`** | **`22.5%`** |
| **`RRTRRT`** | `14 / 18 / 52` | `11 / 22 / 83` | **`25 / 40 / 135`** | **`22.50%`** | **`-214.8 (±47.5)`** | **`32.5%`** |
| **`RRRRTT`** | `7 / 32 / 56` | `12 / 20 / 73` | **`19 / 52 / 129`** | **`22.50%`** | **`-214.8 (±45.7)`** | **`35.5%`** |

---

### 💡 Key Findings & Takeaways

1. **Policy Loss Strongly Tracks Playing Strength:**
   Despite achieving nearly identical total loss (`all loss ≈ 3.69`), actual playing strength aligns closely with **`prob loss`** rather than `wdl loss`. Both hybrid topologies (`RRTRRT` and `RRRRTT`) reach `~1.43` policy loss and outperform the pure-Transformer `TTTT` (`1.5081`) by **~80–85 Elo** across both `SAI` and upstream `Sayuri` benchmarks, reaching parity (`~50.3–50.5%` point win rate) with `SAI b8c160` at `1,200` playouts.
2. **Value-Policy Trade-Off in Pure Transformer (`TTTT`) vs. Residual Hybrids:**
   * **`TTTT` (4-layer pure Transformer):** Excels at global board evaluation (`wdl loss: 0.4104`, `scores loss: 0.0583`), likely because every layer applies global self-attention. However, without early convolutional inductive bias, its local move-prior precision (`prob loss`) plateaus earlier, limiting MCTS search efficiency and costing ~3 hours of extra training runtime (~56h vs. ~53h).
   * **`RRTRRT` & `RRRRTT` (4 Residual + 2 Transformer):** Early residual blocks efficiently extract local tactical/shape features before global attention layers aggregate board-wide context. This yields substantially sharper policy priors (`1.4261` / `1.4372`) at the cost of a higher `wdl loss` (`~0.47`).
3. **Interleaved (`RRTRRT`) vs. Back-Loaded (`RRRRTT`) Placement:**
   At `1,200` playouts, interleaved (`RRTRRT`) and back-loaded (`RRRRTT`) Transformer placements perform virtually identically in Elo (`+3.5` vs. `+1.7` vs. `SAI`; both `-214.8` vs. `Sayuri`), with `RRTRRT` showing a slight edge in `prob loss` (`1.4261` vs. `1.4372`) and `RRRRTT` achieving slightly lower `wdl`/`ownership` loss.

---

## 4. Requirements, Build & Quick Start

### Requirements
* **C++ Engine:** ONNX Runtime (verified with `onnxruntime-linux-x64-1.25.1`) and TensorRT (`10.13+`)
* **Python Training Environment:** PyTorch (`2.6+` with CUDA), `pip install onnxruntime-gpu onnx onnxscript onnxconverter-common`
* **Configuration Reference:** See [`bash/CONFIG.md`](./bash/CONFIG.md) for full details on `selfplay-setting.json` and `selfplay-config.txt`.

### Build from Source (Linux / Windows)
```bash
cmake .. -DBLAS_BACKEND=TENSORRT -DUSE_ZLIB=1 -DSPECIFIC_BOARD_SIZE=9 -DBOARD_SIZE=9 -DONNX_ROOT_DIR=~/Downloads/onnxruntime-linux-x64-1.25.1
cmake --build .
```

### Running Self-Play Training Loop
```bash
cd <path-to-sayuri-repo>/
cp -r bash selfplay-course
cd selfplay-course
bash simple-Multi-Config.sh
touch kill.txt  # Graceful stop signal file monitored by the training loop
```

### Windows Quick Start (Sabaki / GoGui)
1. Download the Windows `.zip` (`trt10.13-cuda12.9` or `trt11.3-cuda13.4`) from [Releases](../../releases) and extract it.
2. Prepare a trained `*-swa.onnx` weight file.
3. In Sabaki, open `Engines` → `Manage Engines...` → `Add`, set `Path` to `sayuri.exe`, and set `Arguments`:
   ```text
   -t 8 -b 4 -w <path-to-model-swa.onnx> --use-optimistic-policy --scoring-rule area -p 1200 --reuse-tree --cpuct-init 1.1 --lcb-reduction 0.3 --score-utility-factor 0.02 --fpu-reduction 0.2
   ```
4. Start a `Board Size 9 × 9`, `Komi 7.0` game. (The first move takes ~10–30s while TensorRT builds and caches the execution plan.)

---

## Acknowledgments & License

Special thanks to the authors of **Sayuri**, **Muon**, **SAI**, and **KataGo** for their foundational open-source work.

> **Note on AI Tools:** Google AI was utilized as a research and engineering assistant during this project for debugging, experimental log analysis, and drafting documentation. All experimental designs, implementations, and benchmark evaluations were verified by the author.

* **Upstream Repository:** [Sayuri](https://github.com/CGLemon/Sayuri.git)
* **Build & Loop Guides:** [`./docs/COMPILE.md`](./docs/COMPILE.md) | [`./docs/ANALYZE.md`](./docs/ANALYZE.md) | [`./bash/README.md`](./bash/README.md)
* **License:** Released under GPLv3 (consistent with upstream Sayuri; see [`LICENSE`](./LICENSE)).

