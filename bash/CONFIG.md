# Configuration File Explanation

## The Training Setting (`selfplay-setting.json`)

The `selfplay-setting.json` file defines the key parameters for the neural network structure and training process. It includes settings for the neural network architecture—such as block stacks (ResNet, Transformer, Mixer), channel sizes, attention mechanisms, and activation functions—as well as training configurations like optimizer selection (`SGD`, `Adam`, `Muon`, `Aurora`), batch size, learning rate schedule, SWA, and ONNX export options.

### Complete Parameter Reference (with Code Defaults)

```jsonc
{
    "NeuralNetwork": {
        "NNType": null,              // Optional network type identifier string (default: null).
        "MaxBoardSize": 19,          // Maximum board size for self-play games. Setting larger than
                                     // the training board size is allowed, though it may hurt performance.
        "NamePostfix": "",           // Optional string appended to saved model filenames.

        "InputChannels": 43,         // Number of input feature planes (required, default: 43).
        "ReductionInput": false,     // Train using minimal local input features (true|false; drops 16 planes when true with Transformer).
        "ResidualChannels": 128,     // Number of channels in the trunk blocks (required).
        "PolicyHeadChannels": 24,    // Number of channels in the policy head (required; legacy alias: "PolicyExtract").
        "ValueHeadChannels": 24,     // Number of channels in the value head (required; legacy alias: "ValueExtract").

        "SeRatio": 2,                // Squeeze ratio of the SE (Squeeze-and-Excitation) module (default: 2).
        "FFNExpansionRatio": 1.5,    // Multiplier for output channels of the conv following DepthwiseConv in MixerBlock (default: 1.5).
        "PolicyHeadType": "Normal",  // Policy head architecture: "Normal" or "RepLK" (or {"Type": "RepLK", "KernelSize": 7}).
        "Activation": "relu",        // Activation function: "identity", "relu", "elu", "silu", "selu", "gelu", "mish", "swish", "hardswish" (default: "relu").
        "BatchNormMode": "renorm",   // Normalization mode: "renorm", "norm", or "fixup" (RMSNorm is fixed inside Transformer blocks).
        "PreActivation": false,      // Apply norm and activation before convolution (true|false). Forced true when using "fixup" or TransformerBlock (unless UseFlexAttention is true).
        "FinalBlockCgroupSize": 32,  // Group size for spatial RMSNormMask at the end of a Transformer trunk (default: 32; set null to use standard BatchNorm2d).

        // --- Transformer & Attention Settings ---
        "TransformerHeads": 3,               // Number of parallel query heads in Multi-Head Attention (default: 3).
        "TransformerKVHeads": 3,             // Number of key/value heads for Grouped-Query Attention (GQA) (default: 3).
        "AttentionQueryHeadDim": null,       // Query dimension per head (default: ResidualChannels / TransformerHeads; must be divisible by 4 for 2D RoPE).
        "AttentionValueHeadDim": null,       // Value dimension per head (default: ResidualChannels / TransformerHeads).
        "AttentionQKNorm": true,             // Apply per-head RMSNorm on Q and K before the attention dot product (default: true).
        "LearnedRoPECastToInputDtype": true, // Under AMP, cast cos/sin rotation tables to input dtype before Q/K rotation (trig tables remain FP32).
        "TransformerFFNRatio": 4,            // Expansion factor for FFN hidden channels inside TransformerBlock (default: 4).
        "UseSwiGLU": true,                   // Use SwiGLU activation in TransformerBlock FFN (if false, uses "Activation").
        "TransformerFFNDepthwiseConv": true, // Include 3x3 DepthwiseConv inside TransformerBlock FFN (default: true).
        "TransformerDropRate": 0.0,          // Dropout rate used in TransformerBlock (default: 0.0).
        "UseHeadSplitMuon": false,           // Enable per-head orthogonalization in Muon for Q/K/V/Out projections (default: false).
        "MuonHeadSplits": null,              // Explicit number of matrix splits for Muon orthogonalization on Q/K/V/Out projections (null = use TransformerHeads / TransformerKVHeads).

        // --- Kernel Fusion & Acceleration ---
        "FusedQKVProj": true,                // Compute Q/K/V (and SwiGLU input/gate) projections as single GEMMs over concatenated weights (default: true).
        "FusedSwigluKernel": false,          // Under fp16/bf16 autocast on CUDA, use fused Triton dual-GEMM SwiGLU kernel (default: false; bypassed when DepthwiseConv is active).
        "FusedRoPEBackward": true,           // On CUDA with FusedQKVProj and MHA (non-GQA), use Triton fused RoPE forward/backward kernels (default: true).
        "UseFlexAttention": false,           // Use PyTorch FlexAttention instead of SDPA (default: false; automatically disables Triton fused RoPE).

        // --- Topological Attention Bias (TAB) ---
        "UseTAB": false,                     // Enable factored Topological Attention Bias (default: false).
        "TABD1": 16,                         // Output channels for TAB first pooling projection layer (default: 16).
        "TABD2": 16,                         // Output channels for TAB second compression layer (default: 16).
        "TABCZ": 32,                         // Number of complex channels assigned to each frequency (default: 32).
        "TABNumTemplates": 32,               // Number of TAB spatial templates (default: 32).
        "TABNumFreqs": 8,                    // Number of learnable 2D RoPE frequencies in TAB (default: 8).
        "TABNumBlocks": 3,                   // Number of equivariant complex residual blocks in TAB (default: 3).
        "TABDilation": 3,                    // Dilation factor for the first conv2d in each TAB block (default: 3).

        // --- Attention Logit Regularization ---
        "AttnLogitPenaltyCap": 30.0,         // Penalize attention layers whose per-head logit upper bound exceeds this cap (default: 30.0; set null to disable).
        "AttnLogitPenaltyCoeff": 1e-3,       // Loss coefficient for the attention logit bound penalty (default: 1e-3).
        "AttnLogitPenaltyBatchFrac": 1.0,    // Fraction of each batch used to compute the attention logit penalty (default: 1.0).

        "Stack": [                    // Supported block types:
                                      // "ResidualBlock", "ResidualBlock-SE",
                                      // "BottleneckBlock", "NestedBottleneckBlock",
                                      // "MixerBlock", "MixerBlockV1", "MixerBlockV2",
                                      // "TransformerBlock", "NestedBottleneckTransformerBlock"
                                      // (Also supports {"Block": "<Type>", "Args": {...}} objects for per-block overrides.)

            "ResidualBlock",          // The first residual block (standard).
            "ResidualBlock",          // The second residual block (standard).
            "ResidualBlock-SE",       // The third residual block with an SE module.
            "ResidualBlock",          // The fourth residual block (standard).
            "ResidualBlock",          // The fifth residual block (standard).
            "ResidualBlock-SE"        // The sixth residual block with an SE module.
        ]
    },

    "Train": {
        "UseGPU": null,              // Set to null for automatic GPU selection (true|false|null).
        "UseFp16": true,             // Enable mixed precision AMP when UseGPU is true (automatically uses bfloat16 for Muon/Aurora if supported).
        "Optimizer": "SGD",          // Optimizer choice: "SGD", "Adam", "Muon", or "Aurora" (default: "SGD").
        "Seed": null,                // Random seed for reproducibility (null or < 0 disables fixed seeding).

        "StepsPerEpoch": 1000,       // Save checkpoint/weights and run validation every this many steps (default: 1000).
        "ValidationSteps": 100,      // Number of validation steps per epoch (if ValidationDirectory is set).
        "VerboseSteps": 1000,        // Interval (in steps) to log training metrics (minimum: 100).
        "MaxStepsPerRunning": 16384000, // Stop training after this many steps in a single process invocation.
        "Workers": 4,                // Number of data loader worker processes (default: max(cpu_count - 2, 1)).
        "BatchSize": 512,            // Effective training batch size (default: 512).
        "MacroFactor": 1,            // Gradient accumulation factor (MacroBatchSize = BatchSize / MacroFactor).
        "BufferSize": 16000,         // Shuffle buffer size in positions (default: 16000; ~256000–524288 recommended for large runs on 32GB+ RAM).

        "DownSampleRate": 6,           // Sampling stride over self-play positions (default: 6; larger values improve data freshness).
        "ChunksIncreasingC": null,     // Base parameter `c` for dynamic replay window growth (default: null = use fixed NumberChunks; e.g., 5000).
        "ChunksIncreasingScale": 1.0,  // Scale multiplier for dynamic replay window calculation.
        "ChunksIncreasingAlpha": 0.75, // Alpha exponent for dynamic replay window calculation.
        "ChunksIncreasingBeta": 0.4,   // Beta parameter for dynamic replay window calculation.
        "NumberChunks": null,          // Maximum number of recent game chunks to load (1 chunk = 1 game by default; null = load all).
        "PolicySurpriseFactor": 0.5,   // KLD-based surprise sampling weight (default: 0.5; 0.0 = uniform, higher favors high-KLD positions).

        // --- Learning Rate & Annealing ---
        "LearningRateSchedule": [
            [0, 0.2]                 // Format: [start_step, initial_lr] or [start_step, max_lr, min_lr_base] for cosine annealing.
        ],
        "WarmUpSteps": 0,            // Number of linear warmup steps from 0 to initial LR.
        "LearningRateAnnealingCycle": 500000, // Cosine annealing cycle length in steps (active for Muon/Aurora when min_lr_base > 0).
        // --- Per-Group LR & Weight Decay Multipliers (Muon / Aurora) ---
        "WeightDecay": 1e-4,                // Base weight decay (used directly for SGD/Adam; Muon/Aurora uses group-specific decay scaled by sqrt(BatchSize/256)).
        "HeadLrFactor": 0.5,                // LR multiplier for policy output head weights (default: 0.5).
        "ValueLrFactor": 0.5,               // LR multiplier for value output head weights (default: 0.5).
        "NoregLrFactor": 1.0,               // LR multiplier for non-regularized parameters (biases, norms).
        "ValueNoregLrFactor": 1.0,          // Additional LR multiplier for value head non-regularized parameters.
        "MuonAdamLrFactor": 0.25,           // LR multiplier for Muon-ineligible (auxiliary AdamW) parameter groups (default: 0.25).
        "InputWdFactor": 1.0,               // Weight decay multiplier for input layer.
        "NormalWdFactor": 1.0,              // Weight decay multiplier for standard hidden layers.
        "NormalAttnWdFactor": 1.5,          // Weight decay multiplier for attention projection layers (default: 1.5).
        "WdFloorFraction": 0.5,             // Minimum RMS floor fraction (relative to init RMS) below which channels are exempt from weight decay.
        // --- Muon / Aurora & Loss Scaling ---
        "UseBatchedMuonNs": true,           // Batch Muon/Aurora updates of identical matrix shapes into compiled Newton-Schulz iterations.
        "UseForeachAuxAdam": true,          // Use torch._foreach multi-tensor kernels for auxiliary AdamW parameter groups.
        "MuonNsBatchSize": 32,              // Maximum batch size for batched Newton-Schulz iterations.
        "MuonNsSteps": 4,                   // Number of Newton-Schulz / Polar Express iterations (default: 4).
        "SoftLossWeight": 0.1,              // Loss weight for softened policy targets (default: 0.1).
        "WdlLossScale": 1.0,                // Scaling factor for Win-Draw-Loss cross-entropy loss.
        "ScoresLossScale": 150,             // Scaling factor for short-term score error prediction.
        "GnormClipScale": 1.0,              // Multiplier relative to the default gradient norm clipping threshold.
        // --- SWA & ONNX Export ---
        "SwaSteps": 100,                    // Interval (in steps) to accumulate Stochastic Weight Averaging (SWA) weights.
        "SwaMaxCount": 16,                  // Maximum number of checkpoints averaged in SWA.
        "ExportONNX": false,                // Export SWA model as FP16-converted ONNX (with FP32 I/O for TensorRT 10/11) instead of legacy .bin.txt (forced true when using TransformerBlock).
        "UseDynamo": true,                  // Use TorchDynamo exporter when ExportONNX is true (default: true).
        "UseCompile": false,                // Enable torch.compile on the training network (default: false).
        "TrainDirectory": "selfplay/data",  // Path to self-play training data directory (required).
        "ValidationDirectory": null,        // Optional path to validation data directory.
        "StorePath": "workspace"            // Output workspace directory for checkpoints, logs, and weights (required).
    }
}
```

#### Kernel Fusion & Triton GPU Kernel Requirements (`selfplay-setting.json`)

When enabling the optional fused projection / Triton GPU kernels under `"NeuralNetwork"`, note the following prerequisite conditions:
* **`"FusedQKVProj": true`** *(default: `true`)*: Concatenates Q/K/V (and SwiGLU input/gate) projections into single GEMMs. Note that when using Grouped-Query Attention (`TransformerKVHeads < TransformerHeads`), Q/K/V weights are still concatenated, while `FusedRoPEBackward` is automatically disabled.
* **`"FusedSwigluKernel": true`** *(default: `false`)*: Uses a fused Triton dual-GEMM SwiGLU kernel. Requires **CUDA GPU**, **`"UseSwiGLU": true`**, **`"TransformerFFNDepthwiseConv": false`** (automatically bypassed when DepthwiseConv is active), and **`"UseFp16": true`** (FP16/BF16 AMP autocast); automatically falls back to standard PyTorch ops on CPU, FP32, or unsupported tile shapes.
* **`"FusedRoPEBackward": true`** *(default: `true`)*: Uses Triton fused 2D RoPE forward/backward kernels. Requires **CUDA GPU**, **`"FusedQKVProj": true`**, **`"TransformerHeads" == "TransformerKVHeads"`** (non-GQA MHA), **`"UseFlexAttention": false`** (enabling `UseFlexAttention` automatically disables Triton fused RoPE), and power-of-two head dimensions (`AttentionQueryHeadDim` and `AttentionValueHeadDim` must be powers of 2, with `AttentionQueryHeadDim` divisible by 4).

#### Deprecated / Removed Parameters (`selfplay-setting.json`)

* `"UseRelPosBias"` and `"UseFFNGPool"`: Removed from `"NeuralNetwork"` (replaced by learnable 2D RoPE + optional `"UseTAB"` in `TransformerAttentionBlock`).
* `"ValueSurpriseFactor"`, `"EndgameFactor"`, `"RenormMaxR"`, and `"RenormMaxD"`: Removed from `"Train"` (not parsed by `config.py`).

---

## The Self-play Engine Configuration File (`selfplay-config.txt`)

The `selfplay-config.txt` file controls the behavior of the C++ self-play engine (`src/config.cc`, `src/selfplay/engine.cc`, `src/mcts/search.cc`). It configures MCTS exploration constants, Gumbel Sequential Halving parameters, board/komi/rule query distributions, playout cap randomization (`fastsearch`), resignation thresholds, and parallel worker counts.

### Complete Flag Reference

```text

# --- Reproducibility & Parallelism ---

--seed -1                       # [Fork Addition] Random seed for C++ RNG (-1 = non-deterministic per-thread seed;
# >= 0 = deterministic base seed with atomic per-thread offset).
--parallel-games 192            # Number of self-play games executed concurrently across worker threads (default: 1).
--batch-size 48                 # GPU inference batch size (defaults to parallel-games / (2 * num_gpus) in selfplay mode).
--cache-memory-mib 1024         # Neural network evaluation cache size in MiB (default: 400; clamped between 5 MiB and 128 GiB).
--early-symm-cache              # Look up 8x dihedral board symmetries in NN cache during early moves (move_num <= board_size).
--reuse-tree                    # Reuse MCTS subtree across moves (enables visit-cap oscillation; if omitted, uses playout-cap).

# --- Opening Diversity & Komi / Handicap Randomization ---

--random-moves-factor 0.18      # Threshold factor for early-game randomized moves (move_num < factor * intersections).
# Note: In self-play, opening random selection is skipped on moves where Gumbel search is active.
--random-opening-prob 0.75      # Probability of starting a game with a temperature-sampled opening sequence followed by fair-komi adjustment.
--random-opening-temp 1.0       # Initial softmax temperature for random opening playouts (decays exponentially with move number).
--komi-stddev 1.5               # Standard deviation (in points) of Gaussian noise added to komi (default: 0.0).
--komi-big-stddev 6.0           # Larger komi noise standard deviation applied occasionally for broad score coverage (default: 0.0).
--komi-big-stddev-prob 0.05     # Probability of applying --komi-big-stddev instead of --komi-stddev (default: 0.0).
--handicap-fair-komi-prob 0.5   # Probability of adjusting komi to a fair value in handicap games before adding komi noise (default: 0.0).

# --- Board Size, Komi & Scoring Rule Queries ---

--selfplay-query bkp:9:7:0.75   # Format: bkp:<board_size>:<komi>:<prob>. Sets board size, base komi, and sampling weight.
--selfplay-query bkp:8:7:0.08   # Additional board/komi query (weights are automatically normalized across all bkp entries).
--selfplay-query bkp:7:7:0.07   # Smaller board queries help stabilize value/WDL predictions across board scales.
--selfplay-query bhp:9:6:0.10   # Format: bhp:<board_size>:<max_handicap>:<prob>. Enables random handicap games (2..max_handicap stones).
--selfplay-query srs:area       # Enable Chinese (area) scoring rules in self-play.
--selfplay-query srs:territory  # Enable Japanese (territory) scoring rules in self-play (automatically includes area scoring).

# --- MCTS Search & Utility Parameters ---

--cpuct-init 0.5                # Base exploration constant c_PUCT (default: 0.5).
--cpuct-base 19652              # Logarithmic scaling base for dynamic c_PUCT growth (default: 19652).
--cpuct-base-factor 1.0         # Multiplier for logarithmic c_PUCT growth term (default: 1.0).
--fpu-reduction 0.25            # First Play Urgency (FPU) value reduction for unvisited interior nodes (default: 0.25).
--root-fpu-reduction 0.25       # FPU value reduction at the root node (defaults to --fpu-reduction if unset).
--lcb-reduction 0.0             # Lower Confidence Bound (LCB) weight (default: 0.02; 0.0 = pure LCB+utility; 1.0 = pure visit-count selection).
--score-utility-factor 0.30     # Weight of expected score-margin utility added to winrate Q-values (default: 0.4).
--score-utility-div 1.0         # Scale divisor applied to board size in the score utility arctan transform (default: 1.0).
--root-policy-temp 1.0          # Softmax temperature applied to root prior policy probabilities (defaults to --policy-temp = 1.0).
--first-pass-bonus              # Add a small score bonus to pass/seki moves under area scoring to encourage clean game termination.

# --- Playouts & Gumbel AlphaZero Search ---

--playouts 256                  # Maximum playouts per move for full-search (training-recorded) turns.
--gumbel                        # Enable Gumbel-Top-k Sequential Halving search at the root.
--gumbel-playouts-threshold 200 # Number of root visits/playouts governed by Gumbel Sequential Halving before falling back to PUCT
# (default: 400; e.g., 200 out of 256 playouts = hybrid Gumbel+PUCT; >= playouts = 100% Pure Gumbel).
--gumbel-prom-visits 2          # Base visit allocation per candidate move in the first round of Sequential Halving (default: 1).
--gumbel-considered-moves 16    # Maximum number of top-logit candidate moves considered in Sequential Halving (default: 16).
--gumbel-c-visit 50.0           # Visit scaling constant c_visit in Gumbel completed-Q transformation (default: 50.0).
--gumbel-c-scale 1.0            # Q-value scaling constant c_scale in Gumbel completed-Q transformation (default: 1.0).
--always-completed-q-policy     # Always construct training policy targets from completed-Q logits (even after Gumbel threshold).
--dirichlet-noise               # Enable Dirichlet exploration noise at the root (typically disabled when --gumbel is active).

# --- Playout Cap Randomization, Early Stopping & Resignation ---

--fastsearch-playouts 50        # Reduced playout budget for fast-search turns (alias: --reduce-playouts). Training data is discarded.
--fastsearch-playouts-prob 0.75 # Probability of using fast-search playouts on a given move (alias: --reduce-playouts-prob).
--random-fastsearch-prob 0.75   # Probability of selecting a logits-Q sampled move during fast-search turns.
--kldgain-per-node 0.000004     # Minimum KLD change per visit required to continue search (0.0 = disabled).
--kldgain-interval 50           # Visit interval at which KLD gain early-stopping is checked (0 = disabled).
--resign-playouts 100           # Reduced playouts used once a side's winrate drops below --resign-threshold.
--resign-threshold 0.05         # Winrate threshold below which a position is flagged as decided (default: 0.1; triggers --resign-discard-prob).
--resign-discard-prob 0.9       # Probability of discarding training samples after a side has fallen below --resign-threshold.

# --- Epoch Length ---

--num-games 1500                # Total number of self-play games generated per selfplay binary invocation.
```
> **Backend & Runtime Notes (`src/neural/trt/trt_forward_pipe.cc`):**
> * Compiled TensorRT plans are cached to disk using a SHA-256 hash of the `.onnx` model, GPU identifier, board size, and batch size across `--mode selfplay`, `--mode gtp`, and `--mode benchmark` (with `NDEBUG`), eliminating redundant engine rebuilds across multi-worker self-play cycles.
> * Exported ONNX models keep FP32 inputs/outputs while converting internal weights and operators to FP16 (`onnxconverter-common`), enabling Strongly Typed FP16 TensorCore execution on both TensorRT 10 and TensorRT 11 (CUDA 13).

