import faulthandler
faulthandler.enable()
import logging
# Set the log level of the onnx_ir._convenience module to ERROR or higher and hide WARNINGs
logging.getLogger("onnx_ir._convenience").setLevel(logging.ERROR)
import warnings
warnings.filterwarnings(
    "ignore",
    message=r"`isinstance\(treespec, LeafSpec\)` is deprecated",
    category=FutureWarning,
)
import os
from dataclasses import dataclass
from itertools import repeat
from typing import List, Sequence, Tuple
import torch
torch._dynamo.config.cache_size_limit = 32
# Dealing with errors regarding aten.sort.stable in onnx.export
from torch._decomp import register_decomposition
# Get definition of internal operator
aten = torch.ops.aten
# A function that internally switches to normal sort (stable=False) when aten.sort.stable is called.
@register_decomposition(aten.sort.stable)
def sort_stable_fallback(input, stable=True, dim=-1, descending=False):
    # Ignore stable=True, which ONNX does not support, and rewrite it to False, and build the graph as a normal sort.
    return aten.sort(input, dim=dim, descending=descending)
#print("==== [INFO] Custom decomposition for aten.sort.stable registered successfully ====")
torch.set_float32_matmul_precision('high')
import torch.nn.functional as F
import torch.distributed as dist
import numpy as np
import random, time, math, os, glob, io, gzip, sys
import argparse
import multiprocessing as mp

from config import Config
from network import Network
from data import Data

from torch.nn import DataParallel
from lazy_loader import LazyLoader, LoaderFlag
from status_dict import StatusDict

def stderr_write(val):
    sys.stderr.write(val)
    sys.stderr.flush()

def stdout_write(val):
    sys.stdout.write(val)
    sys.stdout.flush()

def set_random_seed(seed):
    if seed is None or seed < 0:
        return
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # If strict reproducibility is required—for instance, for a research paper—enable the following
    # (note that this will result in a slight decrease in speed).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def zeropower_via_newtonschulz5(G, steps: int):
    """
    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a
    quintic iteration whose coefficients are selected to maximize the slope at zero. For the purpose
    of minimizing steps, it turns out to be empirically effective to keep increasing the slope at
    zero even beyond the point where the iteration no longer converges all the way to one everywhere
    on the interval. This iteration therefore does not produce UV^T but rather something like US'V^T
    where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt model
    performance at all relative to UV^T, where USV^T = G is the SVD.
    """
    assert G.ndim >= 2 # batched Muon implementation by @scottjmaddox, and put into practice in the record by @YouJiacheng
    a, b, c = (3.4445, -4.7750,  2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A # quintic computation strategy adapted from suggestion by @jxbz, @leloykun, and @YouJiacheng
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X

# Polar Express: per-iteration coefficients with safety factor for numerical stability.
# See https://arxiv.org/abs/2505.16932
_POLAR_EXPRESS_COEFFS = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),  # subsequent coeffs equal this numerically
]
# Apply safety factor for numerical stability (but exclude the last polynomial)
_POLAR_EXPRESS_COEFFS = [
    (a / 1.01, b / 1.01**3, c / 1.01**5)
    for (a, b, c) in _POLAR_EXPRESS_COEFFS[:-1]
] + [_POLAR_EXPRESS_COEFFS[-1]]

def zeropower_via_polar_express(G, steps: int):
    """
    Polar Express iteration for orthogonalization: same NS5 structure but with per-iteration
    coefficients that are tuned for faster convergence, and a slightly more conservative safety
    factor in the initial normalization.
    """
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1, with 1.01 safety factor
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-7)
    # Per-iteration coefficients, repeating the last entry if more steps than coefficients
    hs = _POLAR_EXPRESS_COEFFS[:steps] + list(
        repeat(_POLAR_EXPRESS_COEFFS[-1], steps - len(_POLAR_EXPRESS_COEFFS))
    )
    for a, b, c in hs:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X

def _aurora_polar(update, ns_steps=5, pp_iterations=2, pp_beta=0.5, eps=1e-7, use_polar_express=False):
    """
    Leverage-uniform polar factor for Aurora optimizer.
    For non-square matrices, iteratively applies diagonal preconditioning to equalize
    row norms before orthogonalization. For square matrices, falls back to standard polar.
    See https://tilderesearch.com/blog/aurora
    """
    m, n = update.size(-2), update.size(-1)
    if m == n:
        # Square: no leverage freedom to exploit, standard polar.
        if use_polar_express:
            return zeropower_via_polar_express(update, steps=ns_steps)
        else:
            return zeropower_via_newtonschulz5(update, steps=ns_steps)

    # For wide matrices, transpose to tall, apply, transpose back.
    transposed = m < n
    if transposed:
        update = update.mT
        m, n = n, m

    G32 = update.to(torch.float32)
    target_row_sq = n / m
    row_norm = G32.norm(dim=-1, keepdim=True).clamp_(min=eps)
    D = 1.0 / row_norm
    for k in range(pp_iterations):
        scaled = D * G32
        if use_polar_express:
            U = zeropower_via_polar_express(scaled, steps=ns_steps)
        else:
            U = zeropower_via_newtonschulz5(scaled, steps=ns_steps)
        if k < pp_iterations - 1:
            row_sq = U.to(torch.float32).pow(2).sum(dim=-1, keepdim=True).clamp_(min=eps * eps)
            D = D * (target_row_sq / row_sq).pow(pp_beta)

    if transposed:
        U = U.mT
    return U

def muon_update(grad, momentum, ns_steps=5, beta=0.95, nesterov=True, adjust_lr_fn="match_rms_adamw",
                normuon_v=None, normuon_beta2=0.95, normuon_eps=1e-8, use_polar_express=False):
    """
    Compute the Muon (or NorMuon) update for a single parameter.

    If normuon_v is provided, applies NorMuon: neuron-wise (row-wise) adaptive normalization
    after orthogonalization, with dynamic lr scaling. See https://arxiv.org/abs/2510.05491

    Args:
        grad: The gradient tensor.
        momentum: The first-order momentum buffer (updated in-place).
        ns_steps: Number of Newton-Schulz iterations.
        beta: First-order momentum decay.
        nesterov: Whether to use Nesterov momentum.
        adjust_lr_fn: Learning rate scaling mode. NorMuon requires "match_rms_adamw".
        normuon_v: Per-row second-order momentum buffer (shape (m,)), or None for standard Muon.
        normuon_beta2: Second-order momentum decay for NorMuon.
        normuon_eps: Epsilon for numerical stability in NorMuon row normalization.
        use_polar_express: Use Polar Express iteration instead of standard NS5.
    """
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum, beta) if nesterov else momentum
    if update.ndim == 4: # for the case of conv filters
        update = update.view(len(update), -1)
    if use_polar_express:
        update = zeropower_via_polar_express(update, steps=ns_steps)
    else:
        update = zeropower_via_newtonschulz5(update, steps=ns_steps)

    if normuon_v is not None:
        assert adjust_lr_fn == "match_rms_adamw", \
            f"NorMuon requires adjust_lr_fn='match_rms_adamw', got '{adjust_lr_fn}'"
        # Update per-row second-order momentum: v = beta2 * v + (1 - beta2) * mean_cols(O^2)
        normuon_v.lerp_(update.square().mean(dim=-1).to(normuon_v.dtype), 1 - normuon_beta2)
        # Row-wise normalization: O_hat = O / (sqrt(v) + eps)
        update = update / (normuon_v.sqrt().unsqueeze(-1) + normuon_eps)
        # Dynamic lr scaling: 0.1825 * sqrt(m*n) / ||O_hat||_F
        # Official paper has it as 0.2 here but NorMuon's perfect rowwise normalization produces
        # very slightly larger steps than Muon so we compensate that by scaling with 0.1825 instead of 0.2.
        update *= 0.1825 * (update.size(-2) * update.size(-1))**0.5 / (update.norm() + 1e-30)
    elif adjust_lr_fn == "match_rms_adamw":
        if use_polar_express:
            update *= 0.1825 * max(update.size(-2), update.size(-1))**0.5
        else:
            update *= 0.2 * max(update.size(-2), update.size(-1))**0.5
    elif adjust_lr_fn == "original":
        update *= max(1, update.size(-2) / update.size(-1))**0.5
    else:
        raise AssertionError(f"Unexpected value {adjust_lr_fn=}")
    return update

def aurora_update(grad, momentum, ns_steps=5, beta=0.95, nesterov=True, adjust_lr_fn="match_rms_adamw",
                  pp_iterations=2, pp_beta=0.5, eps=1e-7, use_polar_express=False):
    """
    Compute the Aurora update for a single parameter.
    Aurora is a leverage-aware optimizer that extends Muon with diagonal preconditioning
    to achieve uniform row norms in the polar factor for non-square matrices, preventing
    neuron death in MLP layers.
    See https://tilderesearch.com/blog/aurora

    Args:
        grad: The gradient tensor.
        momentum: The first-order momentum buffer (updated in-place).
        ns_steps: Number of Newton-Schulz iterations per polar call.
        beta: First-order momentum decay.
        nesterov: Whether to use Nesterov momentum.
        adjust_lr_fn: Learning rate scaling mode.
        pp_iterations: Number of preconditioning-polar iterations (K in the paper).
        pp_beta: Damping parameter for the diagonal preconditioner EMA.
        eps: Epsilon for numerical stability.
        use_polar_express: Use Polar Express iteration instead of standard NS5.
    """
    momentum.lerp_(grad, 1 - beta)
    update = grad.lerp_(momentum, beta) if nesterov else momentum
    if update.ndim == 4:  # for the case of conv filters
        update = update.view(len(update), -1)

    update = _aurora_polar(update, ns_steps=ns_steps, pp_iterations=pp_iterations,
                           pp_beta=pp_beta, eps=eps, use_polar_express=use_polar_express)

    if adjust_lr_fn == "match_rms_adamw":
        if use_polar_express:
            update *= 0.1825 * max(update.size(-2), update.size(-1))**0.5
        else:
            update *= 0.2 * max(update.size(-2), update.size(-1))**0.5
    elif adjust_lr_fn == "original":
        update *= max(1, update.size(-2) / update.size(-1))**0.5
    else:
        raise AssertionError(f"Unexpected value {adjust_lr_fn=}")
    return update

def adam_update(grad, buf1, buf2, step, betas, eps):
    buf1.lerp_(grad, 1 - betas[0])
    buf2.lerp_(grad.square(), 1 - betas[1])
    buf1c = buf1 / (1 - betas[0]**step)
    buf2c = buf2 / (1 - betas[1]**step)
    return buf1c / (buf2c.sqrt() + eps)

# Compiled variants used by the batched Newton-Schulz path.
# The number of distinct (batch, rows, cols) shapes per model is small, so per-shape compilation settles quickly.
# These functions accept stacked (B, m, n) input since the underlying implementations already support batched matrices.
# torch.compile mode for the batched Newton-Schulz / Polar Express iterations. cuBLAS picks a
# weak kernel for the small stacked bf16 matmuls involved (e.g. a stack of 32 matrices of size
# 384 x 384), and letting inductor autotune the batched matmul against its Triton templates roughly
# halves the optimizer step on RTX PRO 6000 Blackwell. The autotuning adds some seconds of compile
# time per distinct stacked shape. Set KATAGO_MUON_NS_COMPILE_MODE=default to skip the autotuning.
logging.getLogger("torch._inductor").setLevel(logging.ERROR)
zeropower_via_newtonschulz5_compiled = torch.compile(zeropower_via_newtonschulz5)
zeropower_via_polar_express_compiled = torch.compile(zeropower_via_polar_express)
# Aurora's row preconditioning reduces over the last dim only and its iteration count is fixed, so it
# also accepts stacked (B, m, n) input.
_aurora_polar_compiled = torch.compile(_aurora_polar)

DEFAULT_DISTRIBUTED_BUCKET_CAP_BYTES = 16 * 1024 * 1024

@dataclass(frozen=True)
class _MuonBucketSegment:
    param_index: int
    param_offset: int
    packed_offset: int
    numel: int

@dataclass(frozen=True)
class _MuonFlatBucketPlan:
    collective_numel: int
    owner_numels: Tuple[int, ...]
    segments_by_owner: Tuple[Tuple[_MuonBucketSegment, ...], ...]

@dataclass
class _MuonDistributedLayout:
    params: Tuple[torch.Tensor, ...]
    buckets: Tuple[_MuonFlatBucketPlan, ...]
    send_buffer: torch.Tensor
    gathered_buffer: torch.Tensor

def _build_muon_flat_bucket_plan(
    owner_param_numels: Sequence[Sequence[Tuple[int, int]]],
    bucket_cap_numel: int,
) -> Tuple[_MuonFlatBucketPlan, ...]:
    """Build equal-sized all-gather buckets from one parameter stream per owner.

    Each input item is ``(param_index, numel)``.
    A parameter may be split across buckets, but every element appears exactly once and in parameter-stream order.
    The collective size of a bucket is the largest owner payload in that bucket.
    Shorter owner payloads are padded by the caller.
    """
    if bucket_cap_numel <= 0:
        raise ValueError(f"bucket_cap_numel must be positive, got {bucket_cap_numel}")
    if len(owner_param_numels) <= 0:
        raise ValueError("owner_param_numels must contain at least one owner")

    normalized_streams: List[Tuple[Tuple[int, int], ...]] = []
    for stream in owner_param_numels:
        normalized_stream = []
        for param_index, numel in stream:
            if param_index < 0:
                raise ValueError(f"param_index must be nonnegative, got {param_index}")
            if numel < 0:
                raise ValueError(f"parameter numel must be nonnegative, got {numel}")
            if numel > 0:
                normalized_stream.append((param_index, numel))
        normalized_streams.append(tuple(normalized_stream))

    stream_indices = [0 for _ in normalized_streams]
    param_offsets = [0 for _ in normalized_streams]
    buckets: List[_MuonFlatBucketPlan] = []

    while any(stream_indices[owner] < len(normalized_streams[owner]) for owner in range(len(normalized_streams))):
        owner_numels: List[int] = []
        segments_by_owner: List[Tuple[_MuonBucketSegment, ...]] = []

        for owner, stream in enumerate(normalized_streams):
            packed_offset = 0
            owner_segments: List[_MuonBucketSegment] = []
            while packed_offset < bucket_cap_numel and stream_indices[owner] < len(stream):
                param_index, param_numel = stream[stream_indices[owner]]
                param_offset = param_offsets[owner]
                take = min(param_numel - param_offset, bucket_cap_numel - packed_offset)
                assert take > 0
                owner_segments.append(_MuonBucketSegment(
                    param_index=param_index,
                    param_offset=param_offset,
                    packed_offset=packed_offset,
                    numel=take,
                ))
                packed_offset += take
                param_offset += take
                if param_offset == param_numel:
                    stream_indices[owner] += 1
                    param_offsets[owner] = 0
                else:
                    param_offsets[owner] = param_offset

            owner_numels.append(packed_offset)
            segments_by_owner.append(tuple(owner_segments))

        collective_numel = max(owner_numels)
        assert collective_numel > 0
        buckets.append(_MuonFlatBucketPlan(
            collective_numel=collective_numel,
            owner_numels=tuple(owner_numels),
            segments_by_owner=tuple(segments_by_owner),
        ))

    return tuple(buckets)

class _MuonWithAuxAdamBase(torch.optim.Optimizer):
    """Shared implementation for the single-device and distributed variants.

    Optimization toggles (set the environment variable to 0 to disable for
    debugging or exact regression comparison against the historical kernels):
      KATAGO_MUON_BATCHED_NS (default 1): stack Muon updates with the same
        matrix shape (up to KATAGO_MUON_NS_BATCH_SIZE, default 32) into a single
        compiled Newton-Schulz iteration (for Aurora, a single compiled
        preconditioned polar iteration) rather than one launch sequence per
        scalar launches.
      KATAGO_AUX_ADAM_FOREACH (default 1): use torch._foreach multi-tensor
        kernels for the auxiliary Adam parameter groups.
      KATAGO_MUON_GATHER_BF16_UPDATES (default 1, distributed only): after the
        sharded Newton-Schulz, all-gather the bf16 orthogonalized updates (the
        precision Newton-Schulz already produces) and apply the fp32 scale /
        weight decay / update step identically on every rank, instead of
        all-gathering the updated fp32 parameters. This halves synchronization
        bytes, and parameters stay bitwise identical across ranks and to the
        fp32-gather path. Plain Muon or Aurora with adjust_lr_fn "match_rms_adamw"
        on the batched path only. NorMuon and the scalar path keep the parameter
        all-gather.
    """
    def __init__(self, param_groups, adjust_lr_fn="match_rms_adamw", adam_betas=(0.95, 0.995), adam_eps=1e-6,
                 use_normuon=False, normuon_beta2=0.95, normuon_eps=1e-8,
                 use_aurora=False, aurora_pp_iterations=2, aurora_pp_beta=0.5, aurora_eps=1e-7,
                 ns_steps=5, use_polar_express=False, sort_muon_params=False,
                 use_batched_muon_ns=True, use_foreach_aux_adam=True,
                 gather_bf16_updates_requested=True, muon_ns_batch_size=32):
        self.use_normuon = use_normuon
        self.normuon_beta2 = normuon_beta2
        self.normuon_eps = normuon_eps
        self.use_aurora = use_aurora
        self.aurora_pp_iterations = aurora_pp_iterations
        self.aurora_pp_beta = aurora_pp_beta
        self.aurora_eps = aurora_eps
        self.ns_steps = ns_steps
        self.use_polar_express = use_polar_express
        self.use_batched_muon_ns = use_batched_muon_ns
        self.use_foreach_aux_adam = use_foreach_aux_adam
        self.gather_bf16_updates_requested = gather_bf16_updates_requested
        self.muon_ns_batch_size = int(muon_ns_batch_size)
        if self.muon_ns_batch_size <= 0:
            raise ValueError(f"MuonNsBatchSize must be positive, got {self.muon_ns_batch_size}")
        # Parameter -> per-output-channel weight decay floor norm, see floored_weight_decay_.
        # Empty means plain decay for everything. Not saved in the optimizer state dict, the
        # caller recomputes the floors from stored initialization statistics at every startup.
        self.weight_decay_floor_norms = {}
        if self.use_batched_muon_ns:
            logging.info(f"Muon: using batched Newton-Schulz with batch size {self.muon_ns_batch_size}")
        if self.use_foreach_aux_adam:
            logging.info("Muon: using foreach kernels for auxiliary Adam parameter groups")
        for group in param_groups:
            assert "use_muon" in group
            if group["use_muon"]:
                # Both the distributed and the single-device optimizer sort, so that the position
                # of each parameter in its group, which is what the optimizer state dict is keyed
                # by, is the same whichever class wrote a checkpoint. The distributed class also
                # relies on this order to balance round-robin parameter ownership across ranks.
                if sort_muon_params:
                    group["params"] = sorted(group["params"], key=lambda x: x.size(), reverse=True)
                # defaults
                group["lr"] = group.get("lr", 0.02)
                group["momentum"] = group.get("momentum", 0.95)
                group["weight_decay"] = group.get("weight_decay", 0)
                group["adjust_lr_fn"] = group.get("adjust_lr_fn", adjust_lr_fn)
            else:
                # defaults
                group["lr"] = group.get("lr", 3e-4)
                group["betas"] = group.get("betas", adam_betas)
                group["eps"] = group.get("eps", adam_eps)
                group["weight_decay"] = group.get("weight_decay", 0)
        super().__init__(param_groups, dict())

    def load_state_dict(self, state_dict):
        """Load optimizer state, but drop it with a warning if the saved per-parameter tensors do
        not match the shapes of the parameters at their positions. That happens for checkpoints
        written before the single-device optimizer sorted its Muon groups the same way as the

        distributed one, and the mismatch cannot be repaired from the saved positions alone.
        Momentum and Adam moments are short-lived, so starting them fresh is harmless."""
        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != len(self.param_groups) or any(
            len(saved["params"]) != len(group["params"]) for saved, group in zip(saved_groups, self.param_groups)
        ):
            logging.warning(
                "Optimizer state dict has a different parameter group layout than this optimizer,"
                " dropping optimizer state"
            )
            return
        param_of_id = {}
        for saved, group in zip(saved_groups, self.param_groups):
            for param_id, p in zip(saved["params"], group["params"]):
                param_of_id[param_id] = p
        for param_id, state in state_dict["state"].items():
            p = param_of_id.get(param_id)
            if p is None:
                logging.warning(f"Optimizer state refers to unknown parameter id {param_id}, dropping optimizer state")
                return
            for key, value in state.items():
                if not isinstance(value, torch.Tensor):
                    continue
                expected = (p.shape[0],) if key == "normuon_v" else tuple(p.shape)
                if tuple(value.shape) != expected:
                    logging.warning(
                        f"Optimizer state {key} of shape {tuple(value.shape)} does not match its parameter of shape "
                        f"{expected}, so the parameter order differs from when the checkpoint was written "
                        "(e.g. a single-GPU Muon checkpoint from before Muon groups were sorted). Dropping optimizer state."
                    )
                    return
        super().load_state_dict(state_dict)

    def set_weight_decay_floor_norms(self, floor_norms):
        """Set per-parameter weight decay floors, a dict from parameter to floor norm (see
        floored_weight_decay_). Replaces any floors set before. Parameters absent from the dict,
        or with a floor of 0 or less, get plain weight decay. Every rank must set identical floors."""
        params = set()
        for group in self.param_groups:
            params.update(group["params"])
        for p in floor_norms:
            if p not in params:
                raise ValueError("Weight decay floor given for a tensor that is not an optimizer parameter")
        self.weight_decay_floor_norms = {p: float(f) for p, f in floor_norms.items() if float(f) > 0.0}

    def _apply_updates_with_weight_decay(self, params, updates, lr, weight_decay):
        """Apply p -= lr * (update + d * p) to each parameter, where d is weight_decay for a plain
        parameter and weight_decay * max(0, r - floor) / r per output channel of norm r for a
        parameter with a registered floor. This is the same decay as floored_weight_decay_ with
        a = lr * weight_decay, folded into the update before the single add to the parameter.

        The decay is folded in rather than applied as a separate multiply because the parameters
        are fp32. A separate multiply by (1 - a) is quantized to the fp32 spacing below 1.0, about
        6e-8, so it does nothing when a is below about 3e-8 and is off by tens of percent for a
        up to about 1e-7, which is where a = lr * weight_decay lands at the low end of the learning
        rate schedule and during warmup. Added to an update that is much larger than the fp32
        spacing of the parameter, the decay term survives rounding in expectation. It is still
        lost for an element whose update is zero, since nothing then separates the rounded sum
        from the parameter itself. The expectation argument also assumes the update values are
        spread evenly between fp32 grid points of the parameter. A Muon update is a bf16 value
        times a scale, so its values lie on a coarse comb, and the realized decay is biased by an
        amount that depends on the learning rate, about 1 percent at a = 1e-8 and larger still
        for smaller a, where the decay is in any case negligible.

        The per-channel factors of all floored parameters are computed with multi-tensor kernels,
        so the per-tensor launches are only the row norm and the broadcast multiply-add. The
        updates are consumed and may be modified in place. An update whose dtype differs from its
        parameter is converted first, so the decay term is never rounded to a narrower dtype.
        """
        if len(params) == 0:
            return
        updates = [u if u.dtype == p.dtype else u.to(p.dtype) for p, u in zip(params, updates)]
        if weight_decay != 0.0:
            if len(self.weight_decay_floor_norms) == 0:
                torch._foreach_add_(updates, params, alpha=weight_decay)
            else:
                is_floored = [p.dim() >= 2 and p in self.weight_decay_floor_norms for p in params]
                plain_params = [p for p, f in zip(params, is_floored) if not f]
                plain_updates = [u for u, f in zip(updates, is_floored) if not f]
                floored_params = [p for p, f in zip(params, is_floored) if f]
                floored_updates = [u for u, f in zip(updates, is_floored) if f]
                if len(plain_params) > 0:
                    torch._foreach_add_(plain_updates, plain_params, alpha=weight_decay)
                if len(floored_params) > 0:
                    floors = [self.weight_decay_floor_norms[p] for p in floored_params]
                    norms = [
                        torch.linalg.vector_norm(p, dim=tuple(range(1, p.dim())), dtype=torch.float32)
                        for p in floored_params
                    ]
                    fractions = torch._foreach_sub(norms, floors)
                    torch._foreach_clamp_min_(fractions, 0.0)
                    torch._foreach_clamp_min_(norms, floors)
                    torch._foreach_div_(fractions, norms)
                    torch._foreach_mul_(fractions, weight_decay)
                    torch._foreach_addcmul_(floored_updates, floored_params, [
                        f.to(p.dtype).view(-1, *([1] * (p.dim() - 1))) for f, p in zip(fractions, floored_params)
                    ])
        torch._foreach_add_(params, updates, alpha=-lr)

    def _ensure_muon_state(self, p):
        if p.grad is None:
            # continue
            p.grad = torch.zeros_like(p)  # Force synchronization
        state = self.state[p]
        if len(state) == 0:
            state["momentum_buffer"] = torch.zeros_like(p)
            if self.use_normuon:
                state["normuon_v"] = torch.zeros(p.shape[0], device=p.device, dtype=p.dtype)
        return state

    def _step_muon_param_scalar(self, group, p):
        state = self._ensure_muon_state(p)
        if self.use_aurora:
            update = aurora_update(
                p.grad, state["momentum_buffer"],
                ns_steps=self.ns_steps,
                beta=group["momentum"], adjust_lr_fn=group["adjust_lr_fn"],
                pp_iterations=self.aurora_pp_iterations,
                pp_beta=self.aurora_pp_beta, eps=self.aurora_eps,
                use_polar_express=self.use_polar_express,
            )
        else:
            update = muon_update(
                p.grad, state["momentum_buffer"],
                ns_steps=self.ns_steps,
                beta=group["momentum"], adjust_lr_fn=group["adjust_lr_fn"],
                normuon_v=state.get("normuon_v"),
                normuon_beta2=self.normuon_beta2, normuon_eps=self.normuon_eps,
                use_polar_express=self.use_polar_express,
            )
        self._apply_updates_with_weight_decay([p], [update.reshape(p.shape)], group["lr"], group["weight_decay"])

    def _update_scale(self, matrix_shape):
        """The match_rms_adamw scale for an orthogonalized update of the given 2D shape."""
        m, n = matrix_shape
        return (0.1825 if self.use_polar_express else 0.2) * max(m, n)**0.5

    def _apply_muon_updates(self, group, params, updates, chunk_size=64):
        """Apply weight decay and the scaled update for `params` given their bf16 orthogonalized
        `updates` (same shapes as the params), matching the arithmetic of _step_muon_params_batched:
        scaled = update.to(p.dtype) * scale, then _apply_updates_with_weight_decay.

        Every rank applies this to every Muon parameter, so group["lr"], group["weight_decay"] and
        the weight decay floors must be identical on all ranks for the parameters to stay
        identical across ranks.

        The parameters are processed in chunks so that the fp32 scaled updates of only one chunk are
        alive at a time (the same elementwise ops in the same order, so the result is unchanged).
        """
        for start in range(0, len(params), chunk_size):
            chunk_params = params[start:start + chunk_size]
            scaled = []
            for p, update in zip(chunk_params, updates[start:start + chunk_size]):
                matrix_shape = (len(p), p.numel() // len(p)) if p.ndim == 4 else tuple(p.shape)
                scaled.append(update.to(p.dtype) * self._update_scale(matrix_shape))
            self._apply_updates_with_weight_decay(chunk_params, scaled, group["lr"], group["weight_decay"])

    def _step_muon_params_batched(self, group, param_indices, deferred_updates=None):
        """Same equations as the scalar path, but Newton-Schulz iterations for
        same-shape matrices are launched as one batched computation, and the
        elementwise momentum/Nesterov/scale/weight-decay/apply passes use
        multi-tensor (foreach / stacked) kernels.

        Per-parameter momentum/Nesterov mutation semantics are preserved.
        Only independent computations are regrouped.

        If `deferred_updates` (a dict) is given, the plain-Muon or Aurora match_rms_adamw path does not
        modify the parameters. Instead it stores each parameter's bf16 orthogonalized update (in the
        parameter's shape) into the dict for a later _apply_muon_updates, so the same update can be
        shared across ranks before being applied.
        """
        params = group["params"]
        chosen = []
        for param_index in param_indices:
            p = params[param_index]
            state = self._ensure_muon_state(p)
            chosen.append((p, state))
        if len(chosen) == 0:
            return

        # Momentum + Nesterov for all parameters in a few multi-tensor launches,
        # matching muon_update: momentum.lerp_(grad, 1-beta); grad.lerp_(momentum, beta).
        grads = [p.grad for p, state in chosen]
        momenta = [state["momentum_buffer"] for p, state in chosen]
        torch._foreach_lerp_(momenta, grads, 1 - group["momentum"])
        torch._foreach_lerp_(grads, momenta, group["momentum"])

        entries_by_shape = {}
        # Store restoration information for split parameters: param -> [num_splits, split_dim, [None] * num_splits]
        split_registry = {}

        for p, state in chosen:
            update = p.grad
            matrix = update.view(len(update), -1) if update.ndim == 4 else update
            assert matrix.ndim == 2

            num_splits = getattr(p, "_muon_num_splits", 1)
            split_dim = getattr(p, "_muon_split_dim", 0)

            if num_splits > 1 and matrix.shape[split_dim] % num_splits == 0:
                split_registry[p] = (split_dim, [None] * num_splits)
                for split_idx, sub_mat in enumerate(matrix.chunk(num_splits, dim=split_dim)):
                    was_transposed = sub_mat.shape[0] > sub_mat.shape[1]
                    normalized = sub_mat.mT if was_transposed else sub_mat
                    key = (normalized.device, normalized.dtype, normalized.shape[0], normalized.shape[1])
                    entries_by_shape.setdefault(key, []).append((p, normalized, was_transposed, state, split_idx))
            else:
                was_transposed = matrix.shape[0] > matrix.shape[1]
                normalized = matrix.mT if was_transposed else matrix
                key = (normalized.device, normalized.dtype, normalized.shape[0], normalized.shape[1])
                entries_by_shape.setdefault(key, []).append((p, normalized, was_transposed, state, None))

        apply_params = []
        apply_updates = []

        def _register_completed_update(p, update, split_idx):
            """Once all the split head segments are available, combine them and register the result with `apply_updates` or `deferred_updates`."""
            if split_idx is not None:
                split_dim, parts = split_registry[p]
                parts[split_idx] = update
                if any(part is None for part in parts):
                    return
                update = torch.cat(parts, dim=split_dim)

            if deferred_updates is not None:
                deferred_updates[p] = update.reshape(p.shape).clone(memory_format=torch.contiguous_format)
            else:
                apply_params.append(p)
                apply_updates.append(update.reshape(p.shape).to(p.dtype))

        for entries in entries_by_shape.values():
            for chunk_begin in range(0, len(entries), self.muon_ns_batch_size):
                chunk = entries[chunk_begin:chunk_begin + self.muon_ns_batch_size]
                stacked = torch.stack([entry[1] for entry in chunk], dim=0)
                if self.use_aurora:
                    orthogonalized = _aurora_polar_compiled(
                        stacked, ns_steps=self.ns_steps, pp_iterations=self.aurora_pp_iterations,
                        pp_beta=self.aurora_pp_beta, eps=self.aurora_eps, use_polar_express=self.use_polar_express,
                    )
                elif self.use_polar_express:
                    orthogonalized = zeropower_via_polar_express_compiled(stacked, steps=self.ns_steps)
                else:
                    orthogonalized = zeropower_via_newtonschulz5_compiled(stacked, steps=self.ns_steps)

                if not self.use_normuon and group["adjust_lr_fn"] == "match_rms_adamw":
                    if deferred_updates is not None:
                        for (p, _, was_transposed, state, split_idx), update in zip(chunk, orthogonalized.unbind(dim=0)):
                            if was_transposed:
                                update = update.mT
                            _register_completed_update(p, update, split_idx)
                        continue
                    scale = self._update_scale((orthogonalized.shape[-2], orthogonalized.shape[-1]))
                    scaled = orthogonalized.to(chunk[0][0].dtype) * scale
                    for (p, _, was_transposed, state, split_idx), update in zip(chunk, scaled.unbind(dim=0)):
                        if was_transposed:
                            update = update.mT
                        _register_completed_update(p, update, split_idx)
                    continue

                for (p, _, was_transposed, state, split_idx), update in zip(chunk, orthogonalized.unbind(dim=0)):
                    if was_transposed:
                        update = update.mT
                    normuon_v = None if self.use_aurora else state.get("normuon_v")
                    if normuon_v is not None:
                        assert group["adjust_lr_fn"] == "match_rms_adamw"
                        # ※ When using NorMuon, it must be applied after the full-geometry assembly (prior to any splitting); therefore, the standard Muon approach is recommended.
                        normuon_v.lerp_(update.square().mean(dim=-1).to(normuon_v.dtype), 1 - self.normuon_beta2)
                        update = update / (normuon_v.sqrt().unsqueeze(-1) + self.normuon_eps)
                        update = update * (0.1825 * (update.size(-2) * update.size(-1))**0.5 / (update.norm() + 1e-30))
                    elif group["adjust_lr_fn"] == "match_rms_adamw":
                        if self.use_polar_express:
                            update = update * (0.1825 * max(update.size(-2), update.size(-1))**0.5)
                        else:
                            update = update * (0.2 * max(update.size(-2), update.size(-1))**0.5)
                    elif group["adjust_lr_fn"] == "original":
                        update = update * (max(1, update.size(-2) / update.size(-1))**0.5)
                    else:
                        raise AssertionError(f"Unexpected value adjust_lr_fn={group['adjust_lr_fn']}")
                    _register_completed_update(p, update, split_idx)

        self._apply_updates_with_weight_decay(apply_params, apply_updates, group["lr"], group["weight_decay"])

    def _step_muon_group(self, group, param_indices):
        if self.use_batched_muon_ns:
            self._step_muon_params_batched(group, param_indices)
        else:
            for param_index in param_indices:
                self._step_muon_param_scalar(group, group["params"][param_index])

    def _ensure_adam_state(self, p):
        if p.grad is None:
            # continue
            p.grad = torch.zeros_like(p)  # Force synchronization
        state = self.state[p]
        if len(state) == 0:
            state["exp_avg"] = torch.zeros_like(p)
            state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] = 0
        return state

    def _step_adam_group(self, group):
        if self.use_foreach_aux_adam:
            self._step_adam_group_foreach(group)
            return
        for p in group["params"]:
            state = self._ensure_adam_state(p)
            state["step"] += 1
            update = adam_update(p.grad, state["exp_avg"], state["exp_avg_sq"],
                                 state["step"], group["betas"], group["eps"])
            self._apply_updates_with_weight_decay([p], [update], group["lr"], group["weight_decay"])

    def _step_adam_group_foreach(self, group):
        """Update an auxiliary Adam group with one multi-tensor launch per operation.
        Same update equations as adam_update."""
        entries_by_step = {}
        for p in group["params"]:
            state = self._ensure_adam_state(p)
            state["step"] += 1
            entries_by_step.setdefault(state["step"], []).append((
                p, p.grad, state["exp_avg"], state["exp_avg_sq"],
            ))

        beta1, beta2 = group["betas"]
        adam_lr = group["lr"]
        for step, entries in entries_by_step.items():
            params, grads, exp_avgs, exp_avg_sqs = map(list, zip(*entries))
            torch._foreach_lerp_(exp_avgs, grads, 1 - beta1)
            grads_sq = torch._foreach_mul(grads, grads)
            torch._foreach_lerp_(exp_avg_sqs, grads_sq, 1 - beta2)

            bias_correction1 = 1 - beta1**step
            bias_correction2_sqrt = (1 - beta2**step) ** 0.5
            denominators = torch._foreach_sqrt(exp_avg_sqs)
            torch._foreach_div_(denominators, bias_correction2_sqrt)
            torch._foreach_add_(denominators, group["eps"])
            updates = torch._foreach_div(exp_avgs, denominators)

            # The bias correction is applied through the step size, so the weight decay is scaled
            # up by the same factor to keep the decay per step at adam_lr * weight_decay.
            self._apply_updates_with_weight_decay(
                params, updates, adam_lr / bias_correction1, group["weight_decay"] * bias_correction1
            )

class MuonWithAuxAdam(_MuonWithAuxAdamBase):
    """
    Distributed Muon variant that can be used for all parameters in the network, since it runs an
    internal AdamW for the parameters that are not compatible with Muon. The user must manually
    specify which parameters shall be optimized with Muon and which with Adam by passing in a
    list of param_groups with the `use_muon` flag set.

    The point of this class is to allow the user to have a single optimizer in their code, rather
    than having both a Muon and an Adam which each need to be stepped.

    Muon parameter ownership is sharded round-robin across ranks. After each step the ranks are
    synchronized with reusable flat buckets (one all-gather per ~16 MiB bucket) rather than one
    collective per parameter, in one of two ways. By default (KATAGO_MUON_GATHER_BF16_UPDATES=1,
    plain Muon or Aurora only) each rank gathers the bf16 orthogonalized updates of the other ranks and
    applies the fp32 update arithmetic to every parameter itself, which requires identical lr and
    weight decay on every rank. Otherwise the owners' updated fp32 parameters are gathered.

    Set use_normuon=True to enable NorMuon (neuron-wise normalized Muon), which adds row-wise
    adaptive learning rates after orthogonalization. See https://arxiv.org/abs/2510.05491

    Set use_aurora=True to enable Aurora (leverage-aware optimizer), which uses diagonal
    preconditioning to achieve uniform row norms in the polar factor for non-square matrices.
    See https://tilderesearch.com/blog/aurora

    You can see an example usage below:

    https://github.com/KellerJordan/modded-nanogpt/blob/master/records/052525_MuonWithAuxAdamExample/b01550f9-03d8-4a9c-86fe-4ab434f1c5e0.txt#L470
    ```
    hidden_matrix_params = [p for n, p in model.blocks.named_parameters() if p.ndim >= 2 and "embed" not in n]
    embed_params = [p for n, p in model.named_parameters() if "embed" in n]
    scalar_params = [p for p in model.parameters() if p.ndim < 2]
    head_params = [model.lm_head.weight]

    from muon import MuonWithAuxAdam
    adam_groups = [
        dict(params=head_params, lr=0.22),
        dict(params=embed_params, lr=0.6),
        dict(params=scalar_params, lr=0.04)
    ]
    adam_groups = [dict(**g, betas=(0.8, 0.95), eps=1e-10, use_muon=False) for g in adam_groups]
    muon_group = dict(params=hidden_matrix_params, lr=0.05, momentum=0.95, use_muon=True)
    param_groups = [*adam_groups, muon_group]
    optimizer = MuonWithAuxAdam(param_groups)
    ```
    """
    def __init__(self, param_groups, adjust_lr_fn="match_rms_adamw", adam_betas=(0.95, 0.995), adam_eps=1e-6,
                 use_normuon=False, normuon_beta2=0.95, normuon_eps=1e-8,
                 use_aurora=False, aurora_pp_iterations=2, aurora_pp_beta=0.5, aurora_eps=1e-7,
                 ns_steps=5, use_polar_express=False,
                 distributed_bucket_cap_bytes=DEFAULT_DISTRIBUTED_BUCKET_CAP_BYTES,
                 use_batched_muon_ns=True, use_foreach_aux_adam=True,
                 gather_bf16_updates_requested=True, muon_ns_batch_size=32):
        self.distributed_bucket_cap_bytes = int(distributed_bucket_cap_bytes)
        if self.distributed_bucket_cap_bytes <= 0:
            raise ValueError(f"distributed_bucket_cap_bytes must be positive, got {distributed_bucket_cap_bytes}")
        self._muon_distributed_layouts = None
        self._muon_update_layouts = None
        super().__init__(
            param_groups, adjust_lr_fn=adjust_lr_fn, adam_betas=adam_betas, adam_eps=adam_eps,
            use_normuon=use_normuon, normuon_beta2=normuon_beta2, normuon_eps=normuon_eps,
            use_aurora=use_aurora, aurora_pp_iterations=aurora_pp_iterations,
            aurora_pp_beta=aurora_pp_beta, aurora_eps=aurora_eps,
            ns_steps=ns_steps, use_polar_express=use_polar_express,
            sort_muon_params=True,
            use_batched_muon_ns=use_batched_muon_ns,
            use_foreach_aux_adam=use_foreach_aux_adam,
            gather_bf16_updates_requested=gather_bf16_updates_requested,
            muon_ns_batch_size=muon_ns_batch_size
        )
        # bf16 update gathering requires every Muon group to take the batched plain-Muon or Aurora path.
        self.gather_bf16_updates = (
            self.gather_bf16_updates_requested
            and self.use_batched_muon_ns
            and not self.use_normuon
            and all(group["adjust_lr_fn"] == "match_rms_adamw" for group in self.param_groups if group["use_muon"])
        )
        if self.gather_bf16_updates:
            logging.info("Muon DDP: synchronizing bf16 orthogonalized updates instead of fp32 parameters")

    def _initialize_muon_distributed_layouts(self):
        self._muon_distributed_layouts = self._build_muon_distributed_layouts(buffer_dtype=None)

    def _build_muon_distributed_layouts(self, buffer_dtype):
        """Build the flat all-gather bucket layouts over all Muon parameters.

        buffer_dtype None means the buffers hold parameter values (parameter dtype). Otherwise the
        buffers hold per-element update values of that dtype with the same numel structure.
        """
        world_size = dist.get_world_size()

        # Insertion order follows parameter traversal and is therefore identical
        # across ranks even though each rank's CUDA device index is different.
        layout_builders = {}
        for group in self.param_groups:
            if not group["use_muon"]:
                continue
            for local_index, param in enumerate(group["params"]):
                if not param.is_contiguous():
                    raise ValueError(
                        "Distributed Muon parameter synchronization requires contiguous parameters, "
                        f"got shape={tuple(param.shape)} stride={param.stride()}"
                    )
                key = (param.device, param.dtype)
                if key not in layout_builders:
                    layout_builders[key] = {
                        "params": [],
                        "owner_param_numels": [[] for _ in range(world_size)],
                    }
                builder = layout_builders[key]
                param_index = len(builder["params"])
                builder["params"].append(param)
                owner = local_index % world_size
                builder["owner_param_numels"][owner].append((param_index, param.numel()))

        layouts = []
        total_buckets = 0
        total_workspace_bytes = 0
        for builder in layout_builders.values():
            params = tuple(builder["params"])
            if len(params) <= 0:
                continue
            dtype = params[0].dtype if buffer_dtype is None else buffer_dtype
            element_size = torch.empty((), dtype=dtype).element_size()
            bucket_cap_numel = max(1, self.distributed_bucket_cap_bytes // element_size)
            buckets = _build_muon_flat_bucket_plan(
                builder["owner_param_numels"],
                bucket_cap_numel,
            )
            if len(buckets) <= 0:
                continue
            max_collective_numel = max(bucket.collective_numel for bucket in buckets)
            send_buffer = torch.empty(
                max_collective_numel,
                dtype=dtype,
                device=params[0].device,
            )
            gathered_buffer = torch.empty(
                world_size * max_collective_numel,
                dtype=dtype,
                device=params[0].device,
            )
            layouts.append(_MuonDistributedLayout(
                params=params,
                buckets=buckets,
                send_buffer=send_buffer,
                gathered_buffer=gathered_buffer,
            ))
            total_buckets += len(buckets)
            total_workspace_bytes += (world_size + 1) * max_collective_numel * element_size

        logging.info(
            "Muon DDP flat %s synchronization: %d bucket(s), %.1f MiB reusable workspace per rank",
            "parameter" if buffer_dtype is None else f"{buffer_dtype} update",
            total_buckets,
            total_workspace_bytes / (1024.0 * 1024.0),
        )
        return tuple(layouts)

    def state_dict_for_checkpoint(self):
        """Full optimizer state dict including Muon states owned by other ranks.

        Muon momentum (and NorMuon second-moment) buffers are sharded: each rank
        only steps params[rank::world_size] within each Muon group, so a plain
        rank-0 state_dict() would silently drop the other ranks' buffers and
        they would reinitialize to zero on resume. This gathers every rank's
        owned Muon states onto rank 0.

        COLLECTIVE: every rank must call this at the same point. Returns the
        complete state dict on rank 0 and None on other ranks.
        """
        optimizer_state_dict = self.state_dict()
        rank = dist.get_rank()
        world_size = dist.get_world_size()

        local_muon_state = {}
        for group in optimizer_state_dict["param_groups"]:
            if not group.get("use_muon", False):
                continue
            for local_index, param_id in enumerate(group["params"]):
                if local_index % world_size != rank:
                    continue
                if param_id not in optimizer_state_dict["state"]:
                    continue
                state = optimizer_state_dict["state"][param_id]
                local_muon_state[param_id] = {
                    key: (value.detach().cpu() if isinstance(value, torch.Tensor) else value)
                    for key, value in state.items()
                }

        gathered_muon_state = [None for _ in range(world_size)] if rank == 0 else None
        dist.gather_object(local_muon_state, gathered_muon_state, dst=0)
        if rank != 0:
            return None
        for rank_state in gathered_muon_state:
            if rank_state is None:
                continue
            for param_id, state in rank_state.items():
                optimizer_state_dict["state"][param_id] = state
        return optimizer_state_dict

    def load_state_dict_for_checkpoint(self, state_dict):
        """Load a checkpoint produced by state_dict_for_checkpoint, keeping only
        the locally-owned Muon states on this rank. Because the checkpoint holds
        every rank's Muon states, resuming with a different world size works as
        long as the parameter groups and their ordering are unchanged."""
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        muon_non_local_param_ids = set()
        for group in state_dict["param_groups"]:
            if not group.get("use_muon", False):
                continue
            for local_index, param_id in enumerate(group["params"]):
                if local_index % world_size != rank:
                    muon_non_local_param_ids.add(param_id)
        filtered_state = {
            param_id: state
            for param_id, state in state_dict["state"].items()
            if param_id not in muon_non_local_param_ids
        }
        self.load_state_dict({
            "state": filtered_state,
            "param_groups": state_dict["param_groups"],
        })

    def _synchronize_muon_parameters(self):
        if self._muon_distributed_layouts is None:
            self._initialize_muon_distributed_layouts()
        self._all_gather_over_layouts(
            self._muon_distributed_layouts,
            lambda param: param.detach(),
        )

    def _synchronize_muon_updates(self, updates, owned_params):
        """Fill `updates` (param -> bf16 update, with every parameter in `owned_params` present on
        entry) for every Muon parameter by all-gathering the owned updates."""
        if self._muon_update_layouts is None:
            self._muon_update_layouts = self._build_muon_distributed_layouts(buffer_dtype=torch.bfloat16)
        for layout in self._muon_update_layouts:
            for param in layout.params:
                if param in owned_params:
                    # Sending an absent update would broadcast uninitialized memory to every rank.
                    assert param in updates, "owned Muon parameter has no deferred update to gather"
                    assert updates[param].dtype == torch.bfloat16 and updates[param].shape == param.shape
                elif param not in updates:
                    updates[param] = torch.empty(param.shape, dtype=torch.bfloat16, device=param.device)
        self._all_gather_over_layouts(
            self._muon_update_layouts,
            lambda param: updates[param],
        )

    def _all_gather_over_layouts(self, layouts, tensor_of_param):
        """Bucketed all-gather: each rank sends its owned slices of tensor_of_param(param) and
        writes the other ranks' slices into its copies of their parameters' tensors."""

        rank = dist.get_rank()
        world_size = dist.get_world_size()
        for layout in layouts:
            for bucket in layout.buckets:
                collective_numel = bucket.collective_numel
                owner_numel = bucket.owner_numels[rank]
                send = layout.send_buffer[:collective_numel]

                local_parts = [
                    tensor_of_param(layout.params[segment.param_index]).view(-1)[
                        segment.param_offset:segment.param_offset + segment.numel
                    ]
                    for segment in bucket.segments_by_owner[rank]
                ]
                if len(local_parts) == 1:
                    send[:owner_numel].copy_(local_parts[0])
                elif len(local_parts) > 1:
                    torch.cat(local_parts, dim=0, out=send[:owner_numel])
                else:
                    assert owner_numel == 0
                if owner_numel < collective_numel:
                    send[owner_numel:].zero_()

                gathered = layout.gathered_buffer[:world_size * collective_numel]
                dist.all_gather_into_tensor(gathered, send)
                gathered_by_owner = gathered.view(world_size, collective_numel)

                destination_parts = []
                source_parts = []
                for owner in range(world_size):
                    if owner == rank:
                        continue
                    for segment in bucket.segments_by_owner[owner]:
                        destination_parts.append(
                            tensor_of_param(layout.params[segment.param_index]).view(-1)[
                                segment.param_offset:segment.param_offset + segment.numel
                            ]
                        )
                        source_parts.append(
                            gathered_by_owner[owner, segment.packed_offset:segment.packed_offset + segment.numel]
                        )
                if len(destination_parts) > 0:
                    torch._foreach_copy_(destination_parts, source_parts)

    @torch.no_grad()
    def step(self, closure=None):

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        rank = dist.get_rank()
        world_size = dist.get_world_size()
        deferred_updates = {} if self.gather_bf16_updates else None
        owned_params = set()
        for group in self.param_groups:
            if group["use_muon"]:
                # Round-robin ownership matching the historical layout. All
                # ranks must agree on this assignment; parameters this rank
                # does not own are filled in by the flat synchronization below.
                param_indices = range(rank, len(group["params"]), world_size)
                if deferred_updates is not None:
                    owned_params.update(group["params"][i] for i in param_indices)
                    self._step_muon_params_batched(group, param_indices, deferred_updates=deferred_updates)
                else:
                    self._step_muon_group(group, param_indices)
            else:
                self._step_adam_group(group)

        if deferred_updates is not None:
            # Share the bf16 orthogonalized updates, then every rank applies the identical
            # fp32 arithmetic to every Muon parameter.
            self._synchronize_muon_updates(deferred_updates, owned_params)
            for group in self.param_groups:
                if group["use_muon"] and len(group["params"]) > 0:
                    params = list(group["params"])
                    self._apply_muon_updates(group, params, [deferred_updates[p] for p in params])
        else:
            self._synchronize_muon_parameters()

        return loss

class SingleDeviceMuonWithAuxAdam(_MuonWithAuxAdamBase):
    """
    Non-distributed variant of MuonWithAuxAdam.
    """
    def __init__(self, param_groups, adjust_lr_fn="match_rms_adamw", adam_betas=(0.95, 0.995), adam_eps=1e-6,
                 use_normuon=False, normuon_beta2=0.95, normuon_eps=1e-8,
                 use_aurora=False, aurora_pp_iterations=2, aurora_pp_beta=0.5, aurora_eps=1e-7,
                 ns_steps=5, use_polar_express=False,
                 use_batched_muon_ns=True, use_foreach_aux_adam=True,
                 gather_bf16_updates_requested=True, muon_ns_batch_size=32):
        super().__init__(
            param_groups, adjust_lr_fn=adjust_lr_fn, adam_betas=adam_betas, adam_eps=adam_eps,
            use_normuon=use_normuon, normuon_beta2=normuon_beta2, normuon_eps=normuon_eps,
            use_aurora=use_aurora, aurora_pp_iterations=aurora_pp_iterations,
            aurora_pp_beta=aurora_pp_beta, aurora_eps=aurora_eps,
            ns_steps=ns_steps, use_polar_express=use_polar_express,
            sort_muon_params=True,
            use_batched_muon_ns=use_batched_muon_ns,
            use_foreach_aux_adam=use_foreach_aux_adam,
            gather_bf16_updates_requested=gather_bf16_updates_requested,
            muon_ns_batch_size=muon_ns_batch_size
        )

    @torch.no_grad()
    def step(self, closure=None):

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                self._step_muon_group(group, range(len(group["params"])))
            else:
                self._step_adam_group(group)

        return loss

class ONNXExportWrapper(torch.nn.Module):
    """
    Wrapper class to handle the model's forward pass for ONNX export.
    This handles the complex output structure and makes it ONNX-compatible.
    """
    def __init__(self, model):
        super(ONNXExportWrapper, self).__init__()
        self.model = model
    
    def forward(self, input_feature: torch.Tensor):
        """
        Forward pass that returns a flattened tuple of outputs for ONNX compatibility.
        """
        # Call the original model
        outputs = self.model(input_feature)
        outputs = outputs[0]
        pruned_outputs = tuple([outputs[i] for i in [0, 1, 2, 3]])
        return pruned_outputs

def gather_filenames(root, num_chunks=None, sort_key_fn=None):
    def gather_recursive_files(root):
        l = list()
        for name in glob.glob(os.path.join(root, "*")):
            if os.path.isdir(name):
                l.extend(gather_recursive_files(name))
            else:
                l.append(name)
        return l
    chunks = gather_recursive_files(root)

    if num_chunks:
        if len(chunks) > num_chunks:
            if sort_key_fn is None:
                random.shuffle(chunks)
            else:
                chunks.sort(key=sort_key_fn, reverse=True)
            chunks = chunks[:num_chunks]
    return chunks

class StreamLoader:
    def __init__(self):
        pass

    def func(self, filename):
        stream = None
        if not os.path.isfile(filename):
            return stream

        try:
            if filename.find(".gz") >= 0:
                with gzip.open(filename, "rt") as f:
                    stream = io.StringIO(f.read())
            else:
                with open(filename, "r") as f:
                    stream = io.StringIO(f.read())
        except:
            stdout_write("Could not open the file: {}\n".format(filename))
        return stream

class StreamParser:
    def __init__(self, down_sample_rate, boardsize, policy_surprise_factor=0.0):
        # Use a random sample input data read. This helps improve the spread of
        # games in the shuffle buffer.
        self.down_sample_rate = down_sample_rate

        # We assume each game has 50 positions on average.
        # Adjusted to match one cycle of a 9x9 board (approximately 3,000 games) (800 games x 50 moves = 40,000 positions)
        self.virtual_buffsize = (8000 * 50) if boardsize > 9 else (800 * 50)
        self.running_kld_mean = 1.0
        self.policy_surprise_factor = policy_surprise_factor
        self.num_samples_per_proc = 0

    def _sample(self, data):
        # quick find out the KLD running average so we increase the factor value in
        # the early samples.
        gamma_factor = math.exp((max(self.virtual_buffsize - self.num_samples_per_proc, 0))/ \
                            (self.virtual_buffsize/2.71828182846))
        gamma = (1.0/self.virtual_buffsize) * gamma_factor
        self.running_kld_mean = (1.0 - gamma) * self.running_kld_mean + \
                                    gamma * data.kld
        self.num_samples_per_proc += 1

        # compute policy surprise sample probability
        surprise_freq = (1.0 - self.policy_surprise_factor) + \
                              self.policy_surprise_factor * (data.kld/max(self.running_kld_mean, 1e-6))
        sample_prob = surprise_freq * (1.0 / self.down_sample_rate)

        if self.num_samples_per_proc < self.virtual_buffsize:
            # be sure each worker sees enough games
            return False
        return sample_prob > random.uniform(0.0, 1.0)

    def func(self, stream):
        if not stream:
            return None

        while True:
            data = Data()

            if not data.load_from_stream(stream):
                return None # stream is end

            if self._sample(data):
                data.parse()
                break
        data.apply_symmetry(random.randint(0, 7))
        return data

class BatchGenerator:
    def __init__(self, boardsize, input_channels):
        self.nn_board_size = boardsize
        self.nn_num_intersections = self.nn_board_size * self.nn_board_size
        self.input_channels = input_channels

    def _wrap_data(self, data):
        nn_board_size = self.nn_board_size
        nn_num_intersections = self.nn_num_intersections

        board_size = data.board_size
        num_intersections = data.board_size * data.board_size

        # allocate all buffers
        input_planes = np.zeros((self.input_channels, nn_board_size, nn_board_size))
        prob = np.zeros(nn_num_intersections+1)
        aux_prob = np.zeros(nn_num_intersections+1)
        ownership = np.zeros((nn_board_size, nn_board_size))
        wdl = np.zeros(3)
        all_q_vals = np.zeros(5)
        all_scores = np.zeros(5)

        buf = np.zeros(num_intersections)
        sqr_buf = np.zeros((nn_board_size, nn_board_size))

        # input planes
        for p in range(self.input_channels-6):
            plane = data.planes[p]
            input_planes[p, 0:board_size, 0:board_size] = np.reshape(plane, (board_size, board_size))[:, :]

        input_planes[self.input_channels-6, 0:board_size, 0:board_size] = data.rule
        input_planes[self.input_channels-5, 0:board_size, 0:board_size] = data.wave
        if data.to_move == 1:
            input_planes[self.input_channels-4, 0:board_size, 0:board_size] =  data.komi/20
            input_planes[self.input_channels-3, 0:board_size, 0:board_size] = -data.komi/20
        else:
            input_planes[self.input_channels-4, 0:board_size, 0:board_size] = -data.komi/20
            input_planes[self.input_channels-3, 0:board_size, 0:board_size] =  data.komi/20
        input_planes[self.input_channels-2, 0:board_size, 0:board_size] = (data.board_size**2)/361
        input_planes[self.input_channels-1, 0:board_size, 0:board_size] = 1 # fill ones

        # probabilities
        buf[:] = data.prob[0:num_intersections]
        sqr_buf[0:board_size, 0:board_size] = np.reshape(buf, (board_size, board_size))[:, :]
        prob[0:nn_num_intersections] = np.reshape(sqr_buf, (nn_num_intersections))[:]
        prob[nn_num_intersections] = data.prob[num_intersections]

        # auxiliary probabilities
        buf[:] = data.aux_prob[0:num_intersections]
        sqr_buf[0:board_size, 0:board_size] = np.reshape(buf, (board_size, board_size))[:, :]
        aux_prob[0:nn_num_intersections] = np.reshape(sqr_buf, (nn_num_intersections))[:]
        aux_prob[nn_num_intersections] = data.aux_prob[num_intersections]

        # ownership
        ownership[0:board_size, 0:board_size] = np.reshape(data.ownership, (board_size, board_size))[:, :]
        ownership = np.reshape(ownership, (nn_num_intersections))

        # winrate
        wdl[1 - data.result] = 1

        # all q values
        all_q_vals[0] = data.result
        all_q_vals[1] = data.avg_q
        all_q_vals[2] = data.short_avg_q
        all_q_vals[3] = data.mid_avg_q
        all_q_vals[4] = data.long_avg_q

        # all scores
        all_scores[0] = data.final_score
        all_scores[1] = data.avg_score
        all_scores[2] = data.short_avg_score
        all_scores[3] = data.mid_avg_score
        all_scores[4] = data.long_avg_score

        # weight value
        weight = data.weight

        return (
            input_planes,
            prob,
            aux_prob,
            ownership,
            wdl,
            all_q_vals,
            all_scores,
            weight
        )

    def func(self, data_list):
        batch_planes = list()
        batch_prob = list()
        batch_aux_prob = list()
        batch_ownership = list()
        batch_wdl = list()
        batch_q_vals = list()
        batch_scores = list()
        batch_weight = list()

        for data in data_list:
            planes, prob, aux_prob, ownership, wdl, q_vals, scores, weight = self._wrap_data(data)

            batch_planes.append(planes)
            batch_prob.append(prob)
            batch_aux_prob.append(aux_prob)
            batch_ownership.append(ownership)
            batch_wdl.append(wdl)
            batch_q_vals.append(q_vals)
            batch_scores.append(scores)
            batch_weight.append(weight)

        batch_dict = {
            "planes"    : torch.from_numpy(np.stack(batch_planes, axis=0)).float(),
            "prob"      : torch.from_numpy(np.stack(batch_prob, axis=0)).float(),
            "aux_prob"  : torch.from_numpy(np.stack(batch_aux_prob, axis=0)).float(),
            "ownership" : torch.from_numpy(np.stack(batch_ownership, axis=0)).float(),
            "wdl"       : torch.from_numpy(np.stack(batch_wdl, axis=0)).float(),
            "q_vals"    : torch.from_numpy(np.stack(batch_q_vals, axis=0)).float(),
            "scores"    : torch.from_numpy(np.stack(batch_scores, axis=0)).float(),
            "weight"    : torch.tensor(batch_weight, dtype=torch.float32),
        }
        return batch_dict

class TrainingPipe():
    def __init__(self, cfg):
        self.cfg = cfg
        set_random_seed(self.cfg.seed) # [Addition] Fix the seed before weight initialization

        # The mini-batch size, update the network per batch size
        self.batchsize =  cfg.batchsize

        # The marco batch size and factor, (marco batch size) * factor = batch size
        self.macrobatchsize = cfg.macrobatchsize
        self.macrofactor = cfg.macrofactor

        # Number of cpu for the 'DataLoader'.
        self.num_workers = cfg.num_workers
        self.train_dir = cfg.train_dir
        self.validation_dir = cfg.validation_dir

        # How many last chunks do we load?
        self.num_chunks = cfg.num_chunks
        self.chunks_increasing_c = cfg.chunks_increasing_c
        self.chunks_increasing_scale = cfg.chunks_increasing_scale
        self.chunks_increasing_alpha = cfg.chunks_increasing_alpha
        self.chunks_increasing_beta = cfg.chunks_increasing_beta
        self.num_all_chunks = 0

        # The stpes of storing the last model and validating it per epoch.
        self.steps_per_epoch =  cfg.steps_per_epoch

        # Report the information per this steps.
        self.verbose_steps = max(100, cfg.verbose_steps)

        self.validation_steps = cfg.validation_steps

        # Lazy loader options.
        self.train_buffer_size = self.cfg.buffersize
        self.validation_buffer_size = self.train_buffer_size // 4
        self.down_sample_rate = cfg.down_sample_rate

        # Steps information
        self.current_steps = 0
        self.max_steps_per_running = cfg.max_steps_per_running
        self.max_steps = self.max_steps_per_running + self.current_steps
        self.current_samples = 0

        # Which optimizer do we use?
        self.opt_name = cfg.optimizer

        # Optimizer's parameters.
        self.weight_decay = cfg.weight_decay
        self.lr_schedule = cfg.lr_schedule
        self.lr_annealing_cycle = self.cfg.lr_annealing_cycle
        self.head_lr_factor = cfg.head_lr_factor
        self.value_lr_factor = cfg.value_lr_factor
        self.noreg_lr_factor = cfg.noreg_lr_factor
        self.value_noreg_lr_factor = cfg.value_noreg_lr_factor
        self.muon_adam_lr_factor = cfg.muon_adam_lr_factor
        self.input_wd_factor = cfg.input_wd_factor
        self.normal_wd_factor = cfg.normal_wd_factor
        self.normal_attn_wd_factor = cfg.normal_attn_wd_factor

        # The training device.
        self.use_gpu = cfg.use_gpu
        self.device = torch.device("cuda") if self.use_gpu else torch.device("cpu")
        self.use_amp = cfg.use_fp16 and self.use_gpu
        if (self.opt_name == "Muon" or self.opt_name == "Aurora") and not torch.cuda.is_bf16_supported():
            self.use_amp = False

        if self.use_amp and torch.cuda.is_bf16_supported():
            self.amp_type = torch.bfloat16
        else:
            self.amp_type = torch.float16

        # GradScaler is only required for float16, NOT for bfloat16
        self.use_scaler = self.use_amp and (self.amp_type == torch.float16)
        self.scaler = torch.amp.GradScaler("cuda") if self.use_scaler else None

        self.net = Network(cfg)
        self.net.train()
        self.netname_postfix = cfg.netname_postfix

        # The Store root directory.
        self.store_path = cfg.store_path
        self._status_dict = StatusDict()

        # The SWA setting.
        self.swa_count = 0
        self.swa_max_count = self.cfg.swa_max_count
        self.swa_steps = self.cfg.swa_steps
        self.swa_net = Network(cfg)
        self.swa_net.eval()

        # Warm up steps.
        self.warmup_steps = self.cfg.warmup_steps

        # The sample rate factor for policy
        self.policy_surprise_factor = self.cfg.policy_surprise_factor

        self.attn_logit_penalty_cap = self.cfg.attn_logit_penalty_cap
        self.attn_logit_penalty_coeff = self.cfg.attn_logit_penalty_coeff
        self.attn_logit_penalty_batch_frac = self.cfg.attn_logit_penalty_batch_frac

        self._setup()

    def _setup(self):
        if self.cfg.use_compile:
            self.net = self.net.to(self.device)
            if self.attn_logit_penalty_cap is not None:
                self.net.attn_logit_penalty_cap = self.attn_logit_penalty_cap
                self.net.attn_logit_penalty_batch_frac = self.attn_logit_penalty_batch_frac
            self.module = self.net # linking
            logging.getLogger("torch._inductor").setLevel(logging.ERROR)
            self.net = torch.compile(self.net)
            self.swa_net = self.swa_net.to(self.device)
        else:
            if self.use_gpu:
                self.net = self.net.to(self.device)
                if self.attn_logit_penalty_cap is not None:
                    self.net.attn_logit_penalty_cap = self.attn_logit_penalty_cap
                    self.net.attn_logit_penalty_batch_frac = self.attn_logit_penalty_batch_frac
                self.net = DataParallel(self.net) 
                self.module  = self.net.module
                self.swa_net = self.swa_net.to(self.device)
            else:
                if self.attn_logit_penalty_cap is not None:
                    self.net.attn_logit_penalty_cap = self.attn_logit_penalty_cap
                    self.net.attn_logit_penalty_batch_frac = self.attn_logit_penalty_batch_frac
                self.module  = self.net # Delete .module

        # Copy the initial weights.
        self.swa_net.accumulate_swa(self.module, 0)

        init_lr = self._get_lr_schedule(0)

        # We may fail to load the optimizer. So initializing
        # it before loading it.
        self.opt = None
        if self.opt_name == "Adam":
            self.opt = torch.optim.Adam(
                self.net.parameters(),
                lr=init_lr,
                weight_decay=self.weight_decay,
            )
        elif self.opt_name == "Muon" or self.opt_name == "Aurora":
            self.opt = SingleDeviceMuonWithAuxAdam(
                self._get_param_groups(),
                adjust_lr_fn="match_rms_adamw",
                use_normuon=False,
                use_aurora=True if self.opt_name == "Aurora" else False,
                aurora_pp_iterations=2,  # Number of preconditioning-polar iterations for aurora
                aurora_pp_beta=0.5,      # Damping parameter for aurora diagonal preconditioner
                ns_steps=self.cfg.muon_ns_steps, # Number of Newton-Schulz iterations for muon/aurora
                use_polar_express=True,  # polar factor projection
                use_batched_muon_ns=self.cfg.use_batched_muon_ns,
                use_foreach_aux_adam=self.cfg.use_foreach_aux_adam,
                muon_ns_batch_size=self.cfg.muon_ns_batch_size if self.cfg.use_batched_muon_ns else 32
            )
        elif self.opt_name == "SGD" or not self.opt_name in ["Adam", "SGD"]:
            self.opt_name = "SGD"
            # Recommanded optimizer, the SGD is better than Adam
            # in this kind of training task.
            self.opt = torch.optim.SGD(
                self.net.parameters(),
                lr=init_lr,
                momentum=0.9,
                nesterov=True,
                weight_decay=self.weight_decay,
            )

        # create workspace
        if not os.path.isdir(self.store_path):
            os.makedirs(self.store_path)

        self.weights_path = os.path.join(self.store_path, "weights")
        if not os.path.isdir(self.weights_path):
            os.mkdir(self.weights_path)

        self.swa_weights_path = os.path.join(self.store_path, "swa")
        if not os.path.isdir(self.swa_weights_path):
            os.mkdir(self.swa_weights_path)

        self.checkpoint_path = os.path.join(self.store_path, "checkpoint")
        if not os.path.isdir(self.checkpoint_path):
            os.mkdir(self.checkpoint_path)

        info_file = os.path.join(self.store_path, "info.txt")
        with open(info_file, 'w') as f:
            f.write(self.module.simple_info())

        self._loss_weight_dict = {
            "soft" : self.cfg.soft_loss_weight
        }

    def _get_is_muon_suitable(self, group_name):
        if group_name in ["normal", "normal_attn", "normal_tab", "tab_module"]:
            return True
        elif group_name in ["normal_gamma", "noreg", "output", "output_noreg", "value", "value_noreg", "input", "input_noreg"]:
            return False
        else:
            assert False

    def _get_weight_decay(self, group_name):
        is_muon_suitable = self._get_is_muon_suitable(group_name=group_name)
        if self.opt_name == "Muon" or self.opt_name == "Aurora":
            batch_scaling = math.sqrt(self.batchsize / 256.0)
        else:
            batch_scaling = self.batchsize / 256.0

        if group_name == "input":
            cmdline_wd_factor = self.input_wd_factor
        elif group_name == "normal":
            cmdline_wd_factor = self.normal_wd_factor
        elif group_name == "normal_attn":
            cmdline_wd_factor = self.normal_attn_wd_factor
        else:
            cmdline_wd_factor = 1.0

        wd_scaling = batch_scaling * cmdline_wd_factor

        if group_name in ["input", "normal", "normal_gamma", "output", "value"]:
            if self.opt_name == "Muon" or self.opt_name == "Aurora":
                # Total guess, this configuration was never tested
                return 0.005000 * wd_scaling
            else:
                return 0.000001 * wd_scaling
        elif group_name in ["normal_attn", "normal_tab", "tab_module"]:
            if self.opt_name == "Muon" or self.opt_name == "Aurora":
                return 0.005000 * 0.5 * wd_scaling
            else:
                return 0.000001 * 0.5 * wd_scaling
        elif group_name in ["input_noreg", "noreg"]:
            return 0.00000001 * wd_scaling
        elif group_name in ["output_noreg", "value_noreg"]:
            return 0.00000001 * wd_scaling
        else:
            assert False

    def _get_param_groups(self):
        reg_dict : Dict[str,List] = {}
        self.module.add_reg_dict(reg_dict)
        param_groups = []
        num_reg_dict_params = 0
        for group_name in reg_dict:
            if len(reg_dict[group_name]) > 0:
                param_groups.append({
                    "params": reg_dict[group_name],
                    "group_name": group_name,
                })
                num_reg_dict_params += len(reg_dict[group_name])

        for group in param_groups:
            group["use_muon"] = self._get_is_muon_suitable(group_name=group["group_name"])
            group["weight_decay"] = self._get_weight_decay(group_name=group["group_name"])

        num_params = 0
        for param in self.net.parameters():
            if param.requires_grad:
                num_params += 1
        assert num_params == num_reg_dict_params, "Reg dict does not have entries for all params in model"
        return param_groups

    def _get_lr_schedule(self, num_steps):
        # Get the current learning rate from schedule.
        max_lr = 0.2
        max_s = 0
        lr_base = 0
        for item in self.lr_schedule:
            s, lr, *base_list = item
            base = base_list[0] if base_list else 0
            if s <= num_steps:
                max_lr = lr
                max_s = s
                lr_base = base
            else:
                break

        if self.warmup_steps > 0 and num_steps < self.warmup_steps:
            curr_lr = max_lr * ((num_steps+1)/self.warmup_steps)
            return curr_lr

        if lr_base > 0 and (self.opt_name == "Aurora" or self.opt_name == "Muon"):
            if max_s < self.warmup_steps:
                t_cur = (num_steps - max_s - self.warmup_steps) % self.lr_annealing_cycle
                t = min(t_cur+1, self.lr_annealing_cycle)
                cos_theta = math.cos(math.pi * t / self.lr_annealing_cycle)
                curr_lr = lr_base + 0.5 * (max_lr - lr_base) * (1 + cos_theta)
            else:
                t_cur = (num_steps - max_s) % self.lr_annealing_cycle
                t = min(t_cur+1, self.lr_annealing_cycle)
                cos_theta = math.cos(math.pi * t / self.lr_annealing_cycle)
                curr_lr = lr_base + 0.5 * (max_lr - lr_base) * (1 + cos_theta)
        else:
            curr_lr = max_lr
        return curr_lr

    def _compute_param_init_rms(self, raw_model):
        """RMS of every parameter tensor, keyed by parameter name. Meant to be called on a freshly
        initialized model, before any checkpoint weights are loaded into it. Stored in the train
        state so that the weight decay floors (-wd-floor-frac) can be recomputed at every startup."""
        with torch.no_grad():
            return {
                name: math.sqrt(torch.mean(param.float() * param.float()).item())
                for name, param in raw_model.named_parameters()
            }

    def _set_optimizer_wd_floors(self, optimizer, raw_model, param_init_rms):
        """Register the per-output-channel weight decay floors with the optimizer when
        -wd-floor-frac is set. See floored_weight_decay_ in muon/muon.py."""
        if self.cfg.wd_floor_frac is None:
            return
        floors = {}
        num_zero_init = 0
        for name, param in raw_model.named_parameters():
            if not (param.dim() in (2, 4) and param.shape[0] >= 2 and param[0].numel() >= 2):
                continue
            if name not in param_init_rms:
                raise Exception(
                    f"Parameter {name} has no initialization RMS in the train state,"
                    " so its weight decay floor cannot be computed. "
                    "The stored values do not match this model. Delete train_state.param_init_rms from the checkpoint "
                    "(see edit_checkpoint.py) to have it recomputed."
                )
            floor_norm = self.cfg.wd_floor_frac * param_init_rms[name] * math.sqrt(param[0].numel())
            if floor_norm > 0.0:
                floors[param] = floor_norm
            else:
                num_zero_init += 1
        optimizer.set_weight_decay_floor_norms(floors)
        logging.info(
            f"Weight decay floor frac {self.cfg.wd_floor_frac}: floors set for {len(floors)} weight tensors. "
            f"{num_zero_init} zero-initialized tensors and all non-matrix parameters use plain decay."
        )

    def _load_current_status(self):
        sort_fn = os.path.getmtime
        files = gather_filenames(self.checkpoint_path, 1, sort_key_fn=sort_fn)
        if len(files) == 0:
            self._status_dict.clear()
            self.param_init_rms = self._compute_param_init_rms(self.module) # self.net -> self.module
            self._status_dict.fancy_set(StatusDict.PARAM_INIT_RMS_KEY, self.param_init_rms)
        else:
            checkpoint = files.pop()
            self._status_dict.load(checkpoint, device=torch.device("cpu"))
        self._status_dict.load_module(StatusDict.MODEL_KEY, self.module)
        self._status_dict.load_module(StatusDict.SWA_KEY, self.swa_net)
        self._status_dict.load_module(StatusDict.OPTIM_KEY, self.opt)

        self.current_samples = self._status_dict.fancy_get(StatusDict.SAMPLES_KEY)
        self.current_steps = self._status_dict.fancy_get(StatusDict.STEPS_KEY)
        self.module.update_parameters(self.current_steps)

        # Update effective seed deterministically with current_steps to prevent duplicate shuffling across restarts
        self.effective_seed = (self.cfg.seed + self.current_steps) if (self.cfg.seed is not None and self.cfg.seed >= 0) else self.cfg.seed
        set_random_seed(self.effective_seed)

        self.swa_count = self._status_dict.fancy_get(StatusDict.SWA_COUNT_KEY)

        self.param_init_rms = self._status_dict.fancy_get(StatusDict.PARAM_INIT_RMS_KEY)
        if self.param_init_rms is None:
            self.param_init_rms = self._compute_param_init_rms(self.module) # Add `self._` and change to `self.module`

        curr_lr = self._get_lr_schedule(self.current_steps)

        if self.opt_name == "Muon" or self.opt_name == "Aurora":
            for param in self.opt.param_groups:
                if param["group_name"] in ["input_noreg", "noreg"]:
                    param["lr"] = curr_lr * self.noreg_lr_factor
                elif param["group_name"] in ["output_noreg", "output"]:
                    param["lr"] = curr_lr * self.head_lr_factor
                    if param["group_name"] == "output_noreg":
                        param["lr"] *= self.noreg_lr_factor
                elif param["group_name"] in ["value_noreg", "value"]:
                    param["lr"] = curr_lr * self.value_lr_factor
                    if param["group_name"] == "value_noreg":
                        param["lr"] *= self.value_noreg_lr_factor
                elif param["group_name"] in ["normal", "normal_attn", "normal_tab", "tab_module"]:
                    param["lr"] = curr_lr * 2.0
                else:
                    param["lr"] = curr_lr
                if not self._get_is_muon_suitable(group_name=param["group_name"]):
                    param["lr"] *= self.muon_adam_lr_factor
                param["weight_decay"] = self._get_weight_decay(group_name=param["group_name"])
        else:
            for param in self.opt.param_groups:
                param["lr"] = curr_lr
                param["weight_decay"] = self.weight_decay
        self._set_optimizer_wd_floors(self.opt, self.module, self.param_init_rms) # self.net -> self.module
        self.max_steps = self.max_steps_per_running + self.current_steps
        stdout_write("Current steps is {}. Will stop the training at {}.\n".format(self.current_steps, self.max_steps))

    def _save_current_status(self):
        self._validate_the_last_model()
        netname = "{}{}".format(self.module.get_name(), self.netname_postfix)
        status = "{}-s{}-c{}".format(netname, self.current_steps, self.num_all_chunks)
        if not self.num_chunks is None:
            status += "-w{}".format(self.num_chunks)

        checkpoint = os.path.join(
            self.checkpoint_path, "{}-status.pt".format(status))
        self._status_dict.set_module(StatusDict.MODEL_KEY, self.module)
        self._status_dict.set_module(StatusDict.SWA_KEY, self.swa_net)
        self._status_dict.set_module(StatusDict.OPTIM_KEY, self.opt)
        self._status_dict.fancy_set(StatusDict.STEPS_KEY, self.current_steps)
        self._status_dict.fancy_set(StatusDict.SAMPLES_KEY, self.current_samples)
        self._status_dict.fancy_set(StatusDict.SWA_COUNT_KEY, self.swa_count)
        self._status_dict.fancy_set(StatusDict.PARAM_INIT_RMS_KEY, self.param_init_rms)
        self._status_dict.fancy_set(StatusDict.JSON_KEY, self.cfg.json_str)
        self._status_dict.save(checkpoint)

        if self.cfg.export_onnx:
            onnx_model_name = os.path.join(
                self.swa_weights_path, "{}-swa.onnx".format(status))
            # Set model to evaluation mode
            self.swa_net.eval()
            # Temporarily save and disable fused flag O for ONNX export.
            # Get the current settings from all TransformerAttentionBlocks in the SWA net.
            orig_flags = []
            for block in self.swa_net.residual_tower:
                if hasattr(block, "fused_rope_backward"): # TransformerAttentionBlock or its stack
                    orig_flags.append((
                        block,
                        block.fused_rope_backward,
                        block.fused_qkv_proj,
                        block.fused_gate_proj,
                        block.fused_swiglu_kernel
                    ))
                    # Force everything to False for ONNX compatibility
                    block.fused_rope_backward = False
                    block.fused_qkv_proj = False
                    block.fused_gate_proj = False
                    block.fused_swiglu_kernel = False
                elif hasattr(block, "blockstack"): # The case for NestedBottleneckTransformerBlock
                    for sub_block in block.blockstack:
                        orig_flags.append((
                            sub_block,
                            sub_block.fused_rope_backward,
                            sub_block.fused_qkv_proj,
                            sub_block.fused_gate_proj,
                            sub_block.fused_swiglu_kernel
                        ))
                        sub_block.fused_rope_backward = False
                        sub_block.fused_qkv_proj = False
                        sub_block.fused_gate_proj = False
                        sub_block.fused_swiglu_kernel = False
            # Create wrapper for ONNX export
            wrapper = ONNXExportWrapper(self.swa_net)
            wrapper.eval()
            # Create dummy inputs
            batch_size = 8 
            input_feature = torch.randn(
                batch_size,
                self.cfg.input_channels,
                self.cfg.boardsize,
                self.cfg.boardsize,
                dtype=torch.float32,
                device=self.device
            )
            input_feature[:,0,:,:]=1.0
            # Prepare inputs and input names
            inputs = [input_feature]
            input_names = ['InputFeature']
            output_names = ['output_prob', 'output_prob_pass', 'output_val', 'output_ownership']
            if self.cfg.use_dynamo:
                # For dynamo, we need to provide dynamic_shapes as a dict or tuple
                # Now that forward has explicit arguments, we can use a dict matching input names
                dynamic_shapes = {
                    'input_feature': {0: "batch_size"}
                }
                dynamic_axes = None # dynamo uses dynamic_shapes
            else:
                dynamic_shapes = None
                dynamic_axes = {
                    'input_feature': {0: "batch_size"},
                    'output_prob': {0: "batch_size"},
                    'output_prob_pass': {0: "batch_size"},
                    'output_val': {0: "batch_size"},
                    'output_ownership': {0: "batch_size"}
                }

            try:
                with torch.no_grad():
                    torch.onnx.export(
                        wrapper,            # model to export
                        tuple(inputs),      # inputs of the model
                        onnx_model_name,    # filename of the ONNX model
                        export_params=True, # When ``f`` is specified: If false, parameters (weights) will not be exported
                        opset_version=18,
                        input_names=input_names,       # Rename inputs for the ONNX model
                        output_names=output_names,     # Rename outputs for the ONNX model
                        dynamic_axes=dynamic_axes,     # Deprecated: Prefer specifying dynamic_shapes when dynamo=True
                        dynamic_shapes=dynamic_shapes, # A dictionary or a tuple of dynamic shapes for the model inputs
                        verbose=False,                 # Whether to enable verbose logging
                        dynamo=self.cfg.use_dynamo,    # True or False to select the exporter to use
                        external_data=False,           # Whether to save the model weights as an external data file
                        report=False                   # Whether to generate a markdown report for the export process
                    )
            finally:
                # Always restore the original acceleration flag regardless of whether
                # the export is successful or unsuccessful.
                for block, frb, fqp, fgp, fsk in orig_flags:
                    block.fused_rope_backward = frb
                    block.fused_qkv_proj = fqp
                    block.fused_gate_proj = fgp
                    block.fused_swiglu_kernel = fsk
            # Add metadata (and convert internal ops to FP16 for TensorRT 10/11)
            try:
                import onnx
                onnx_model = onnx.load(onnx_model_name)

                if self.cfg.use_fp16:
                    import warnings
                    from onnxconverter_common import float16
                    #from onnx import helper
                    # Inputs and outputs (InputFeature, output_*) are kept in FP32,
                    # while internal weights and computations are converted to FP16.
                    # Recognized as Strongly Typed FP16 in both TensorRT 10 and 11
                    # Extract all node names belonging to CustomRMSNorm and RMSNormMask.
                    norm_keywords = (
                        "attn_norm", "ffn_norm", "q_norm", "k_norm",
                        "tab_norm", "final_block", "rmsnorm"
                    )
                    if self.cfg.use_dynamo:
                        norm_node_block_list = []
                        for node in onnx_model.graph.node:
                            # When dynamo=True, the hierarchical name is included in the output name
                            # and metadata_props instead of node.name
                            meta_str = " ".join(
                                f"{m.key}:{m.value}" for m in getattr(node, "metadata_props", [])
                            )
                            # Also add node.input to search
                            # (to pick up weight name residual_tower.2.attn_norm.weight)
                            search_target = f"{node.name} {' '.join(node.input)} {' '.join(node.output)} {meta_str}".lower()
                            if any(kw in search_target for kw in norm_keywords):
                                if node.name:
                                    norm_node_block_list.append(node.name)
                    else:
                        norm_node_block_list = [
                            node.name for node in onnx_model.graph.node
                            if node.name and any(kw in node.name.lower() for kw in norm_keywords)
                        ]

                    with warnings.catch_warnings():
                        warnings.filterwarnings(
                            "ignore",
                            message="the float32 number .* will be truncated to .*",
                            category=UserWarning,
                        )
                        onnx_model = float16.convert_float_to_float16(
                            onnx_model,
                            keep_io_types=True,
                            op_block_list=[
                                "Softmax", "LogSoftmax", "ReduceMean", "Pow", "Sqrt", "Div"
                            ],
                            node_block_list=norm_node_block_list
                            # op_block_list=["ReduceSum", "LayerNormalization"]
                            #    "Softmax", "LogSoftmax",
                            #    "LayerNormalization", "BatchNormalization",
                            #    "ReduceMean", "ReduceSum", "ReduceMax",
                            #    "Pow", "Sqrt", "Div", "Exp", "Sigmoid", "Tanh"
                            #]
                        )

                # Add metadata_props (Apply this after FP16 conversion to prevent the loss of metadata.)
                cpu_swa_net = self.swa_net.to("cpu")
                meta = cpu_swa_net.get_meta_data()
                # Clear existing metadata if any to avoid duplicates
                if hasattr(onnx_model, "metadata_props"):
                    del onnx_model.metadata_props[:]
                for key, value in meta.items():
                    meta_entry = onnx_model.metadata_props.add()
                    meta_entry.key = key
                    meta_entry.value = value
                # Save the model with metadata
                onnx.save(onnx_model, onnx_model_name)
                if self.use_gpu:
                    self.swa_net = self.swa_net.to(self.device)
            except ImportError as e:
                raise AssertionError(f"Required package not installed (onnx / onnxconverter-common): {e}")
            except Exception as e:
                raise AssertionError(f"Failed to convert/add metadata to ONNX: {e}")
            return
        weights_name = os.path.join(
            self.weights_path, "{}.bin.txt".format(status))
        cpu_module = self.module.to("cpu")
        cpu_module.transfer_to_bin(weights_name)

        swa_weights_name = os.path.join(
            self.swa_weights_path, "{}-swa.bin.txt".format(status))
        cpu_swa_net = self.swa_net.to("cpu")
        cpu_swa_net.transfer_to_bin(swa_weights_name)

        if self.use_gpu:
            self.module = self.module.to(self.device)
            self.swa_net = self.swa_net.to(self.device)

    def _init_loader(self):
        def compute_window_size(N, c=5000, scale=1.0, alpha=0.75, beta=0.4):
            return round(scale * c * (1 + beta * (math.pow(N/c, alpha) - 1) / alpha))

        self._stream_loader = StreamLoader()
        self._stream_parser = StreamParser(self.down_sample_rate, self.cfg.boardsize, self.policy_surprise_factor)
        self._batch_gen = BatchGenerator(self.cfg.boardsize, self.cfg.input_channels)

        self.num_all_chunks = len(gather_filenames(self.train_dir))
        if not self.chunks_increasing_c is None:
            # Compute the best window size for self-play learning. The formula is based on
            # "Accelerating Self-Play Learning in Go". Please see the formula here,
            # https://arxiv.org/abs/1902.10565v5
            num_chunks_for_window = compute_window_size(
                N = self.num_all_chunks,
                c = self.chunks_increasing_c,
                scale = self.chunks_increasing_scale,
                alpha = self.chunks_increasing_alpha,
                beta = self.chunks_increasing_beta
            )
            num_chunks_upper = self.num_all_chunks \
                if self.num_chunks is None else min(self.num_all_chunks, self.num_chunks)
            self.num_chunks = min(num_chunks_upper, num_chunks_for_window)
        sort_fn = os.path.getmtime
        chunks = gather_filenames(self.train_dir, self.num_chunks, sort_fn)

        stdout_write("Load the last {} chunks from all {} chunks...\n".format(len(chunks), self.num_all_chunks))

        self.train_flag = LoaderFlag()
        self.train_lazy_loader = LazyLoader(
            filenames = chunks,
            stream_loader = self._stream_loader,
            stream_parser = self._stream_parser,
            batch_generator = self._batch_gen,
            num_workers = self.num_workers,
            buffer_size = self.train_buffer_size,
            batch_size = self.macrobatchsize,
            flag = self.train_flag,
            seed = self.effective_seed # Use step-offset seed
        )
        # Try to get the first batch, be sure that the loader is ready.
        batch = next(self.train_lazy_loader)

        if self.validation_dir and os.path.isdir(self.validation_dir):
            self.validation_flag = LoaderFlag()
            self.validation_lazy_loader = LazyLoader(
                filenames = gather_filenames(self.validation_dir, len(chunks), sort_fn),
                stream_loader = self._stream_loader,
                stream_parser = self._stream_parser,
                batch_generator = self._batch_gen,
                num_workers = max(1, round(0.25 * self.num_workers)),
                buffer_size = self.validation_buffer_size,
                batch_size = self.macrobatchsize,
                flag = self.validation_flag,
                seed = self.effective_seed # [Change] Use step-offset seed
            )
            # Try to get the first batch, be sure that the loader is ready.
            batch = next(self.validation_lazy_loader)
            self.validation_flag.set_suspend_flag()
        else:
            self.validation_dir = None
            self.validation_lazy_loader = None

    def _break_loader(self):
        self.train_flag.set_stop_flag()
        try:
            _, _ = self._gather_data_from_loader(True)
        except StopIteration:
            pass

        if self.validation_lazy_loader:
            self.validation_flag.set_stop_flag()
            try:
                _, _ = self._gather_data_from_loader(False)
            except StopIteration:
                pass

    def _get_new_running_loss_dict(self, all_loss_dict):
        running_loss_dict = dict()
        running_loss_dict["steps"] = 0
        for k, v in all_loss_dict.items():
            running_loss_dict[k] = 0
        return running_loss_dict

    def _accumulate_loss(self, running_loss_dict, all_loss_dict):
        for k, v in all_loss_dict.items():
            running_loss_dict[k] += v.item()
        running_loss_dict["steps"] += 1./self.macrofactor
        return running_loss_dict

    def _handle_loss(self, all_loss_dict):
        for k, v in all_loss_dict.items():
            v /= self.macrofactor
        loss = all_loss_dict["loss"]
        return loss, all_loss_dict

    def _get_current_info(self, speed, running_loss_dict):
        curr_lr = self._get_lr_schedule(self.current_steps)
        info = str()
        info += "[steps: {}, samples: {}, speed: {:.2f}, learning rate: {}, batch size: {}] ->".format(
                    self.current_steps,
                    self.current_samples,
                    speed,
                    curr_lr,
                    self.batchsize)
        steps = running_loss_dict["steps"]
        info += " all loss: {:.4f},".format(running_loss_dict["loss"]/steps)
        info += " prob loss: {:.4f},".format(running_loss_dict["prob_loss"]/steps)
        info += " aux prob loss: {:.4f},".format(running_loss_dict["aux_prob_loss"]/steps)
        info += " soft prob loss: {:.4f},".format(running_loss_dict["soft_prob_loss"]/steps)
        info += " soft aux prob loss: {:.4f},".format(running_loss_dict["soft_aux_prob_loss"]/steps)
        info += " optimistic loss: {:.4f},".format(running_loss_dict["optimistic_loss"]/steps)
        info += " ownership loss: {:.4f},".format(running_loss_dict["ownership_loss"]/steps)
        info += " wdl loss: {:.4f},".format(running_loss_dict["wdl_loss"]/steps)
        info += " Q values loss: {:.4f},".format(running_loss_dict["q_vals_loss"]/steps)
        info += " scores loss: {:.4f},".format(running_loss_dict["scores_loss"]/steps)
        info += " errors loss: {:.4f}".format(running_loss_dict["errors_loss"]/steps)
        return info

    def _save_current_info(self, speed, running_loss_dict, filename):
        line_log = self._get_current_info(speed, running_loss_dict)
        stdout_write(line_log + "\n")

        log_file = os.path.join(self.store_path, filename)
        with open(log_file, 'a') as f:
            f.write(line_log + "\n")

    def _gather_data_from_loader(self, use_training=True):
        # Fetch the next batch data from disk.
        if use_training:
            batch_dict = next(self.train_lazy_loader)
        else:
            if self.validation_lazy_loader is None:
                return None, None
            batch_dict = next(self.validation_lazy_loader)

        # Move the data to the current device.
        if self.use_gpu:
            for k, v in batch_dict.items():
                batch_dict[k] = v.to(self.device, non_blocking=True)

        # Gather batch data
        planes = batch_dict["planes"]
        target = (
            batch_dict["prob"],
            batch_dict["aux_prob"],
            batch_dict["ownership"],
            batch_dict["wdl"],
            batch_dict["q_vals"],
            batch_dict["scores"],
            batch_dict["weight"]
        )
        return planes, target

    def _validate_the_last_model(self):
        if self.validation_lazy_loader is None:
            return
        stdout_write("Validate the network performance...\n")
        self.net.eval()
        self.validation_flag.reset_flag()
        self.train_flag.set_suspend_flag()

        running_loss_dict = dict()
        total_steps = self.validation_steps * self.macrofactor
        clock_time = time.time()

        with torch.no_grad():
            for _ in range(total_steps):
                symm = random.randrange(8) # Generated within a loop

                planes, target = self._gather_data_from_loader(False)
                if self.cfg.use_compile:
                    planes = planes.to(self.device)
                    target_to = ()
                    for prediction in target:
                        prediction  = prediction.to(self.device)
                        target_to += (prediction, )
                    _, all_loss_dict = self.net(
                        planes,
                        target=target_to, # get=target,
                        use_symm=True,
                        symm=symm, # addition
                        loss_weight_dict=self._loss_weight_dict
                    )
                else:
                    _, all_loss_dict = self.net(
                        planes,
                        target=target,
                        use_symm=True,
                        loss_weight_dict=self._loss_weight_dict
                    )
                _, all_loss_dict = self._handle_loss(all_loss_dict)

                if len(running_loss_dict) == 0:
                    running_loss_dict = self._get_new_running_loss_dict(all_loss_dict)
                running_loss_dict = self._accumulate_loss(running_loss_dict, all_loss_dict)

        elapsed = time.time() - clock_time
        self._save_current_info(self.validation_steps/elapsed, running_loss_dict, "validation.log")
        self.net.train()
        self.validation_flag.set_suspend_flag()
        self.train_flag.reset_flag()

    def fit_and_store(self):
        self._load_current_status()
        self._init_loader()

        stdout_write("Start training loop...\n")

        running_loss_dict = dict()
        keep_running = True # true will keep the loop
        macro_steps = 0 # actually network forwarding times
        clock_time = time.time() # current time stamp

        while keep_running:
            for _ in range(self.steps_per_epoch):
                planes, target = self._gather_data_from_loader(True)

                # forward and backward for loss
                with torch.amp.autocast("cuda", enabled=self.use_amp, dtype=self.amp_type):
                    symm = random.randrange(8) # Generated within a loop

                    if self.cfg.use_compile:
                        planes = planes.to(self.device)
                        target_to = ()
                        for batch_dict in target:
                            batch_dict = batch_dict.to(self.device)
                            target_to += (batch_dict, )
                        _, all_loss_dict = self.net(
                            planes,
                            target=target_to,
                            use_symm=True,
                            symm=symm, # addition
                            loss_weight_dict=self._loss_weight_dict
                        )
                    else:
                        _, all_loss_dict = self.net(
                            planes,
                            target=target,
                            use_symm=True,
                            loss_weight_dict=self._loss_weight_dict
                        )
                    loss, all_loss_dict = self._handle_loss(all_loss_dict)

                    if self.attn_logit_penalty_cap is not None:
                        attn_pen_sum = self.module.attn_logit_penalty_per_sample.mean() * self.batchsize
                        loss = loss + self.attn_logit_penalty_coeff * attn_pen_sum

                if self.use_scaler:
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.opt)
                else:
                    loss.backward()
                macro_steps += 1

                # accumulate loss
                if len(running_loss_dict) == 0:
                    running_loss_dict = self._get_new_running_loss_dict(all_loss_dict)
                running_loss_dict = self._accumulate_loss(running_loss_dict, all_loss_dict)
 
                if math.isnan(running_loss_dict["loss"]):
                    stdout_write("The gradient is explosion. Stop the training...\n")
                    steps = running_loss_dict["steps"]
                    print(f"steps: {steps}")
                    if math.isnan(running_loss_dict["prob_loss"]):
                        print(f" prob loss: NaN")
                    else:
                        print(f" prob loss: {running_loss_dict['prob_loss']/steps:.4f}")
                    if math.isnan(running_loss_dict["aux_prob_loss"]):
                        print(f" aux prob loss: NaN")
                    else:
                        print(f" aux prob loss: {running_loss_dict['aux_prob_loss']/steps:.4f}")
                    if math.isnan(running_loss_dict["soft_prob_loss"]):
                        print(f" soft prob loss: NaN")
                    else:
                        print(f" soft prob loss: {running_loss_dict['soft_prob_loss']/steps:.4f}")
                    if math.isnan(running_loss_dict["soft_aux_prob_loss"]):
                        print(f" soft aux prob loss: NaN")
                    else:
                        print(f" soft aux prob loss: {running_loss_dict['soft_aux_prob_loss']/steps:.4f}")
                    if math.isnan(running_loss_dict["optimistic_loss"]):
                        print(f" optimistic loss: NaN")
                    else:
                        print(f" optimistic loss: {running_loss_dict['optimistic_loss']/steps:.4f}")
                    if math.isnan(running_loss_dict["ownership_loss"]):
                        print(f" ownership loss: NaN")
                    else:
                        print(f" ownership loss: {running_loss_dict['ownership_loss']/steps:.4f}")
                    if math.isnan(running_loss_dict["wdl_loss"]):
                        print(f" wdl loss: NaN")
                    else:
                        print(f" wdl loss: {running_loss_dict['wdl_loss']/steps:.4f}")
                    if math.isnan(running_loss_dict["q_vals_loss"]):
                        print(f" Q values loss: NaN")
                    else:
                        print(f" Q values loss: {running_loss_dict['q_vals_loss']/steps:.4f}")
                    if math.isnan(running_loss_dict["scores_loss"]):
                        print(f" scores loss: NaN")
                    else:
                        print(f" scores loss: {running_loss_dict['scores_loss']/steps:.4f}")
                    if math.isnan(running_loss_dict["errors_loss"]):
                        print(f" errors loss: NaN")
                    else:
                        print(f" errors loss: {running_loss_dict['errors_loss']/steps:.4f}")
                    keep_running = False
                    break

                if macro_steps % self.macrofactor == 0:
                    # clip grad
                    if self.opt_name == "Muon" or self.opt_name == "Aurora":
                        gnorm_cap = 11000.0
                    elif self.cfg.mode == "fixup":
                        gnorm_cap = 2500.0
                    else:
                        gnorm_cap = 5500.0
                    gnorm_cap *= math.sqrt(self.batchsize / 256.0)
                    gnorm_cap *= self.cfg.gnorm_clip_scale
                    torch.nn.utils.clip_grad_norm_(
                        self.net.parameters(), max_norm=gnorm_cap).detach().cpu().item()

                    # update network parameters
                    if self.use_scaler:
                        self.scaler.step(self.opt)
                        self.scaler.update()
                    else:
                        self.opt.step()
                    self.opt.zero_grad()

                    # update current count
                    self.current_steps += 1
                    self.current_samples += self.batchsize
                    self.module.update_parameters(self.current_steps)

                    if self.current_steps % self.verbose_steps == 0:
                        # update time stamp
                        elapsed = time.time() - clock_time
                        clock_time = time.time()

                        # dump the verbose and save the log file
                        self._save_current_info(self.verbose_steps/elapsed, running_loss_dict, "training.log")
                        running_loss_dict = self._get_new_running_loss_dict(all_loss_dict)

                    # update SWA model
                    if self.current_steps % self.swa_steps == 0:
                        if self.current_steps <= self.warmup_steps:
                            # During warm-up, SWA is not accumulated and is overwritten with the latest model
                            # (preventing initial weight from being mixed in)
                            self.swa_net.accumulate_swa(self.module, 0)
                            self.swa_count = 0
                        else:
                            # Overwrite the first point with swa_count=0 and accumulate the moving average from then on
                            self.swa_net.accumulate_swa(self.module, self.swa_count)
                            self.swa_count = min(self.swa_count + 1, self.swa_max_count)

                    # update learning rate
                    curr_lr = self._get_lr_schedule(self.current_steps)
                    if self.opt_name == "Adam" or self.opt_name == "SGD":
                        for param in self.opt.param_groups:
                            param["lr"] = curr_lr
                    else:
                        for param in self.opt.param_groups:
                            if param["group_name"] in ["input_noreg", "noreg"]:
                                param["lr"] = curr_lr * self.noreg_lr_factor
                            elif param["group_name"] in ["output_noreg", "output"]:
                                param["lr"] = curr_lr * self.head_lr_factor
                                if param["group_name"] == "output_noreg":
                                    param["lr"] *= self.noreg_lr_factor
                            elif param["group_name"] in ["value_noreg", "value"]:
                                param["lr"] = curr_lr * self.value_lr_factor
                                if param["group_name"] == "value_noreg":
                                    param["lr"] *= self.value_noreg_lr_factor
                            elif param["group_name"] in ["normal", "normal_attn", "normal_tab", "tab_module"]:
                                param["lr"] = curr_lr * 2.0
                            else:
                                param["lr"] = curr_lr
                            if not self._get_is_muon_suitable(group_name=param["group_name"]):
                                param["lr"] *= self.muon_adam_lr_factor
                            param["weight_decay"] = self._get_weight_decay(group_name=param["group_name"])

                # stop the training if achieving max steps
                if self.current_steps >= self.max_steps:
                    keep_running = False
                    break

            # store the last network
            self._save_current_status()
        self._break_loader()
        stdout_write("Training is over.\n")

def train_process(args):
    cfg = Config(args.json)

    # overwrite some values
    if not args.workspace is None:
        cfg.store_path = args.workspace
    if not args.seed is None: # [Addition] Prioritize command-line arguments
        cfg.seed = args.seed

    pipe = TrainingPipe(cfg)
    pipe.fit_and_store()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-j", "--json", metavar="<string>",
                        help="The setting json file name.", type=str)
    parser.add_argument("-w", "--workspace", metavar="<string>",
                        help="Overwrite the store path.", type=str)
    parser.add_argument("-s", "--seed", metavar="<int>",
                        help="Random seed for reproducibility.", type=int, default=None) # [Addition]
    args = parser.parse_args()

    if args.json == None:
        stdout_write("Please give the setting json file.\n")
    else:
        train_process(args)
    os._exit(0)
