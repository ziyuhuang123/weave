"""Upstream MegaMoE base (``WEAVE_KERNEL_BASE=v2``).

Python side of the v2 snapshot.  The kernel, its host heuristics and its buffer layout
are verbatim upstream: SGLang's bundled DeepGEMM, ``sgl-project/DeepGEMM`` branch
``release/v0.2.9`` (commit ``a40e4ac``), MIT License.  The classes and functions below
mirror that commit's ``deep_gemm/mega/__init__.py``; the only weave-side changes are the
lazy ``torch`` import (weave must stay importable without CUDA), the ``_C.v2`` namespace,
and dropping the BF16 / SM90 / pre-dispatch entry points that weave already has its own
newer versions of.

One kernel serves both precisions: ``mma_type`` is passed straight through to the host,
which turns it into the ``MmaKind`` template argument (``fp8xfp4`` -> ``MXFP8FP4``,
``nvfp4xnvfp4`` -> ``NVFP4``, ``mxf4xmxf4`` -> ``MXFP4``).

The v2 buffer layout differs from weave's legacy one: it adds ``x_scales`` (per-token
FP32 global scales for NVFP4) and an optional ``gathered_y`` tail for ``broadcast_y``.
A v2 buffer therefore cannot be reused as a legacy base, or vice versa.

Measured against the installed upstream on B300 (6 model shapes x EP{1,2,4} x both
precisions): outputs are bit-identical, and weave is consistently 0.3-1.3% *faster*.
The kernel source is byte-identical; the difference is the compile target.  weave's JIT
builds SM103 as ``sm_103f`` (see csrc/runtime/jit.hpp) while upstream builds it as
``sm_100f``, which costs a 192 B stack frame plus 180 local loads.  Verified from the
cubins in ~/.cache/weave_moe/jit/cache (sm_103f) vs ~/.dj/cache (sm_100f).
"""
from __future__ import annotations

import os
import types
from typing import Any, Optional, Tuple, Union

torch = None  # type: ignore[assignment]
symm_mem = None  # type: ignore[assignment]
dist = None  # type: ignore[assignment]

KERNEL_BASE_ENV = "WEAVE_KERNEL_BASE"


def normalize_kernel_base(raw: Optional[Any], default: str = "v2", *, allow_sgl: bool = False) -> str:
    """Normalize ``WEAVE_KERNEL_BASE``: ``v2`` (default) or ``v1`` (alias ``legacy``)."""
    if raw is None:
        return default
    val = str(raw).strip().lower()
    if not val:
        return default
    if val in ("v2", "2"):
        return "v2"
    if val in ("v1", "1", "legacy"):
        return "v1"
    if allow_sgl and val == "v2_sgl":
        return "v2_sgl"
    raise ValueError(f"Invalid WEAVE_KERNEL_BASE={raw!r} (expected 'v2' or 'v1')")


def kernel_base(default: str = "v2") -> str:
    """``WEAVE_KERNEL_BASE``: ``v2`` selects the upstream v2 base (default), ``v1``/``legacy`` falls back."""
    return normalize_kernel_base(os.environ.get(KERNEL_BASE_ENV), default=default)


def use_v2() -> bool:
    return kernel_base() == "v2"


def _ensure_torch():
    global torch, symm_mem, dist
    if torch is None:
        import torch as _torch
        torch = _torch
        try:
            import torch.distributed._symmetric_memory as _symm_mem
            import torch.distributed as _dist
            symm_mem = _symm_mem
            dist = _dist
        except Exception:
            pass
    return torch


def _align(x: int, y: int) -> int:
    return ((x + y - 1) // y) * y


_C_V2 = None


def _c():
    # Cached: this sits on the per-call path, and re-importing plus a hasattr check on
    # every launch is measurable next to a ~180us kernel.
    global _C_V2
    if _C_V2 is None:
        from .. import _C
        if not hasattr(_C, "v2"):
            raise RuntimeError(
                "weave_moe._C has no `v2` submodule; the extension was built without "
                "csrc/v2/python_api_v2.cpp. Rebuild with `python setup.py build_ext --inplace`."
            )
        _C_V2 = _C.v2
    return _C_V2


# Upstream refuses the fork's retired FP4 env vars rather than silently remapping them:
# honouring them would hand packed-layout kernels unpacked weights.
def _check_legacy_fp4_acts_env() -> None:
    for name in ("DG_USE_FP4_ACTS", "DG_USE_MXF4_KIND"):
        if int(os.environ.get(name, "0")) != 0:
            raise RuntimeError(
                f"`{name}` is no longer supported; it is replaced by the symmetric buffer's "
                f"`mma_type`. Pass mma_type='mxf4xmxf4' (per-32 UE8M0 scales) or "
                f"'nvfp4xnvfp4' (per-16 UE4M3) to the v2 buffer, and the SAME mma_type to "
                f"transform_weights_for_mega_moe_v2()."
            )


# Upstream spells the MMA kinds differently from weave's canonical precision names.
_WEAVE_PRECISION = {"fp8xfp4": "fp8xfp4", "nvfp4xnvfp4": "fp4xfp4"}


class SymmBufferV2:
    """Symmetric buffer in the upstream v2 layout (adds ``x_scales`` / ``gathered_y``)."""

    kernel_base = "v2"

    @property
    def weave_precision(self) -> Optional[str]:
        """Weave's canonical precision name for this buffer's upstream ``mma_type``."""
        return _WEAVE_PRECISION.get(self.mma_type)

    def __init__(self, group: Any,
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 num_shared_experts: int = 0,
                 mma_type: str = "fp8xfp4",
                 activation: str = "swiglu",
                 base: Optional["SymmBufferV2"] = None,
                 gather_output: bool = False):
        _ensure_torch()
        _c()
        num_max_tokens_per_rank = _align(num_max_tokens_per_rank,
                                         _c().get_token_alignment_for_mega_moe())
        assert activation in ("swiglu", "swigluoai", "situ"), f"Unsupported activation `{activation}`"
        assert activation != "situ" or mma_type in ("fp8xfp4", "fp8xfp8", "nvfp4xnvfp4"), \
            "`situ` activation is supported only for `fp8xfp4`, `fp8xfp8` and `nvfp4xnvfp4` MegaMoE"
        _check_legacy_fp4_acts_env()
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type = mma_type
        self.activation = activation

        layout_args = (group.size(), num_experts,
                       num_max_tokens_per_rank, num_topk,
                       hidden, intermediate_hidden,
                       mma_type, activation,
                       num_shared_experts)
        num_bytes = _c().get_symm_buffer_size_for_mega_moe(*layout_args)
        # `gather_output` appends every rank's output rows at the end for `broadcast_y`
        num_gathered_bytes = group.size() * num_max_tokens_per_rank * hidden * 2 if gather_output else 0
        num_bytes = _align(num_bytes, 128) + num_gathered_bytes
        if base is None:
            allocator = torch if group.size() == 1 else symm_mem
            self.buffer = allocator.empty(num_bytes, dtype=torch.int8, device="cuda")
            self.handle = (
                types.SimpleNamespace(buffer_ptrs=[self.buffer.data_ptr()])
                if group.size() == 1
                else symm_mem.rendezvous(self.buffer, group=group)
            )
            self.buffer.zero_()
            torch.cuda.synchronize()
            self.group.barrier()
        else:
            if not isinstance(base, SymmBufferV2):
                raise ValueError("v2 base reuse requires a SymmBufferV2 (the layouts differ)")
            assert base.buffer is not None and base.handle is not None and base.group is group, \
                "Cannot reuse an invalid symmetric buffer"
            assert num_bytes <= base.buffer.nbytes, \
                (f"The reused Mega MoE config requires {num_bytes} bytes, "
                 f"but the symmetric buffer only has {base.buffer.nbytes} bytes")
            assert num_gathered_bytes == 0 or base.gathered_y is not None, \
                "The reused buffer has no gathered output"
            self.buffer = base.buffer
            self.handle = base.handle
        self.gathered_y = (
            self.buffer[self.buffer.nbytes - num_gathered_bytes:].view(torch.bfloat16).view(-1, hidden)
            if gather_output else None)

        (self.x, self.x_sf,
         self.topk_idx, self.topk_weights,
         self.shared_l1_acts, self.shared_l1_acts_sf,
         self.shared_l2_acts, self.shared_l2_acts_sf,
         self.l1_acts, self.l1_acts_sf,
         self.l2_acts, self.l2_acts_sf,
         self.x_scales) = _c().slice_symm_buffer_for_mega_moe(self.buffer, *layout_args)

    def destroy(self):
        if self.buffer is not None and getattr(self.buffer, "is_cuda", False):
            torch.cuda.synchronize()
        self.handle = None
        for name in (
            "x", "x_sf", "topk_idx", "topk_weights",
            "shared_l1_acts", "shared_l1_acts_sf",
            "shared_l2_acts", "shared_l2_acts_sf",
            "l1_acts", "l1_acts_sf", "l2_acts", "l2_acts_sf",
            "x_scales", "gathered_y",
        ):
            setattr(self, name, None)
        self.buffer = None
        self.group = None


def _interleave_weights(t, gran: int = 8):
    """[gate: 0..7, up: 0..7, gate: 8..15, up: 8..15, ...] instead of [gate | up]."""
    _ensure_torch()
    assert t.dim() in (2, 3)
    squeeze_group_dim = t.dim() == 2
    if squeeze_group_dim:
        t = t.unsqueeze(0)
    g, n, *rest = t.shape
    half = n // 2
    gate = t[:, :half].reshape(g, half // gran, gran, *rest)
    up = t[:, half:].reshape(g, half // gran, gran, *rest)
    result = torch.empty_like(t).copy_(torch.stack([gate, up], dim=2).reshape(g, n, *rest))
    return result.squeeze(0) if squeeze_group_dim else result


def _interleave_weights_packed_fp4(t):
    """Dense ``kind::mxf4`` gate/up interleave: two packed FP4 values per byte."""
    _ensure_torch()
    assert t.dim() in (2, 3)
    squeeze_group_dim = t.dim() == 2
    if squeeze_group_dim:
        t = t.unsqueeze(0)
    g, n, *rest = t.shape
    half = n // 2
    assert half % 16 == 0
    gate = t[:, :half].reshape(g, half // 16, 16, *rest)
    up = t[:, half:].reshape(g, half // 16, 16, *rest)
    result = torch.cat([gate[:, :, 0::2], up[:, :, 0::2], gate[:, :, 1::2], up[:, :, 1::2]], dim=2)
    result = torch.empty_like(t).copy_(result.reshape(g, n, *rest))
    return result.squeeze(0) if squeeze_group_dim else result


def _transpose_sf_for_utccp(sf):
    _ensure_torch()
    assert sf.dtype == torch.int and sf.dim() in (2, 3)
    squeeze_group_dim = sf.dim() == 2
    if squeeze_group_dim:
        sf = sf.unsqueeze(0)
    num_groups, mn, packed_sf_k = sf.shape
    assert mn % 128 == 0
    result = (sf.reshape(num_groups, -1, 4, 32, packed_sf_k)
                .transpose(2, 3)
                .reshape(num_groups, mn, packed_sf_k))
    result = torch.empty_like(sf).copy_(result)
    return result.squeeze(0) if squeeze_group_dim else result


def transform_weights_for_mega_moe_v2(
    l1_weights: Union[Any, Tuple[Any, Any]],
    l2_weights: Union[Any, Tuple[Any, Any]],
    activation: str = "swiglu",
    mma_type: str = "fp8xfp4",
):
    """Upstream weight transform.  ``mma_type`` must match the buffer's."""
    assert activation in ("swiglu", "swigluoai", "situ"), f"Unsupported activation `{activation}`"
    assert activation != "situ" or (
        isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple)
    ), "`situ` activation needs quantized (weight, sf) MegaMoE weights"
    if isinstance(l1_weights, tuple):
        interleave = _interleave_weights_packed_fp4 if mma_type in ("mxf4xmxf4", "nvfp4xnvfp4") \
            else _interleave_weights
        l1_transformed = (interleave(l1_weights[0]), _transpose_sf_for_utccp(interleave(l1_weights[1])))
        l2_transformed = (l2_weights[0], _transpose_sf_for_utccp(l2_weights[1]))
    else:
        l1_transformed = _interleave_weights(l1_weights)
        l2_transformed = l2_weights
    return l1_transformed, l2_transformed


def transform_scales_for_mega_moe_v2(l1_scales, l2_scales):
    """Canonical [gate; up] packed MN-major NVFP4 scales -> MegaMoE layout."""
    return (_transpose_sf_for_utccp(_interleave_weights_packed_fp4(l1_scales)),
            _transpose_sf_for_utccp(l2_scales))


_WEIGHT_LAYOUTS = {
    "gate_up_block8": "gate_up_block8", "megamoe": "gate_up_block8",
    "row_shuffled": "row_shuffled", "trtllm": "row_shuffled",
    "gate_up_interleaved": "gate_up_interleaved",
    "up_gate_block16": "up_gate_block16",
}


def _validate_weight_layout(weight_layout, shared_l1_weights, shared_l2_weights) -> str:
    if weight_layout not in _WEIGHT_LAYOUTS:
        raise ValueError(f"Unsupported MegaMoE weight layout: {weight_layout!r}")
    weight_layout = _WEIGHT_LAYOUTS[weight_layout]
    if weight_layout != "gate_up_block8" and (shared_l1_weights is not None or shared_l2_weights is not None):
        raise ValueError(f"{weight_layout} weight layout does not support shared experts")
    return weight_layout


def _validate_global_num_tokens(global_num_tokens, num_ranks, num_max_tokens_per_rank) -> None:
    if global_num_tokens is None:
        return
    if not 0 <= global_num_tokens <= num_ranks * num_max_tokens_per_rank:
        raise ValueError(
            f"`global_num_tokens` must be in [0, {num_ranks * num_max_tokens_per_rank}] "
            f"(EP ranks x num_max_tokens_per_rank); got {global_num_tokens}"
        )


def fp8_fp4_mega_moe_v2(y,
                        l1_weights: Tuple[Any, Any],
                        l2_weights: Tuple[Any, Any],
                        sym_buffer: SymmBufferV2,
                        shared_l1_weights: Optional[Tuple[Any, Any]] = None,
                        shared_l2_weights: Optional[Tuple[Any, Any]] = None,
                        cumulative_local_expert_recv_stats=None,
                        recipe: Tuple[int, int, int] = (1, 1, 32),
                        activation: str = "swiglu",
                        activation_clamp: Optional[float] = None,
                        fast_math: bool = True,
                        use_x_scales: bool = False,
                        l1_alphas=None,
                        l2_alphas=None,
                        l2_act_scales=None,
                        weight_layout: str = "gate_up_block8",
                        global_num_tokens: Optional[int] = None,
                        post_expert_norm: bool = False,
                        post_expert_norm_weight=None,
                        post_expert_norm_eps: float = 1e-6,
                        post_expert_norm_weight_first: bool = False,
                        broadcast_y: bool = False):
    """Upstream unified MegaMoE: ``fp8xfp4`` / ``mxf4xmxf4`` / ``nvfp4xnvfp4``."""
    _ensure_torch()
    if not isinstance(sym_buffer, SymmBufferV2):
        raise ValueError("The v2 MegaMoE base requires a SymmBufferV2")
    weight_layout = _validate_weight_layout(weight_layout, shared_l1_weights, shared_l2_weights)
    if broadcast_y:
        gathered_y = sym_buffer.gathered_y
        assert gathered_y is not None and y.dtype == gathered_y.dtype and \
            y.untyped_storage().data_ptr() == gathered_y.untyped_storage().data_ptr() and \
            y.storage_offset() == gathered_y.storage_offset(), \
            "`broadcast_y` needs `y` to be a leading slice of `sym_buffer.gathered_y`"
    _validate_global_num_tokens(global_num_tokens, sym_buffer.group.size(), sym_buffer.num_max_tokens_per_rank)
    if weight_layout == "row_shuffled" and sym_buffer.mma_type != "nvfp4xnvfp4":
        raise ValueError("Row-shuffled (TRT-LLM) weights require NVFP4 MMA")
    if weight_layout in ("gate_up_interleaved", "up_gate_block16") and \
            sym_buffer.mma_type not in ("nvfp4xnvfp4", "fp8xfp8"):
        raise ValueError("Gate/up interleaved weights require NVFP4 or FP8xFP8 MMA")
    if use_x_scales and sym_buffer.mma_type != "nvfp4xnvfp4":
        raise ValueError(
            "`use_x_scales` is only supported for `nvfp4xnvfp4`; "
            f"got mma_type={sym_buffer.mma_type!r}"
        )

    l1_weights_data, l1_weights_sf = l1_weights
    l2_weights_data, l2_weights_sf = l2_weights
    shared_l1_data, shared_l1_sf = shared_l1_weights if shared_l1_weights is not None else (None, None)
    shared_l2_data, shared_l2_sf = shared_l2_weights if shared_l2_weights is not None else (None, None)
    # Positional: pybind's keyword matching over 30+ arguments is measurable per call.
    _c().fp8_fp4_mega_moe(
        y,
        l1_weights_data, l1_weights_sf,
        l2_weights_data, l2_weights_sf,
        sym_buffer.buffer,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        recipe, sym_buffer.mma_type,
        activation,
        shared_l1_data, shared_l1_sf,
        shared_l2_data, shared_l2_sf,
        cumulative_local_expert_recv_stats,
        activation_clamp,
        fast_math, use_x_scales,
        l1_alphas, l2_alphas, l2_act_scales,
        post_expert_norm, post_expert_norm_weight,
        post_expert_norm_eps,
        post_expert_norm_weight_first,
        weight_layout, global_num_tokens,
        broadcast_y,
    )


def nvfp4_mega_moe_v2(y,
                      l1_weights: Tuple[Any, Any],
                      l2_weights: Tuple[Any, Any],
                      sym_buffer: SymmBufferV2,
                      shared_l1_weights: Optional[Tuple[Any, Any]] = None,
                      shared_l2_weights: Optional[Tuple[Any, Any]] = None,
                      cumulative_local_expert_recv_stats=None,
                      activation: str = "swiglu",
                      activation_clamp: Optional[float] = None,
                      fast_math: bool = True,
                      use_x_scales: bool = False,
                      l1_alphas=None,
                      l2_alphas=None,
                      l2_act_scales=None,
                      weight_layout: str = "gate_up_block8",
                      global_num_tokens: Optional[int] = None,
                      post_expert_norm: bool = False,
                      post_expert_norm_weight=None,
                      post_expert_norm_eps: float = 1e-6,
                      post_expert_norm_weight_first: bool = False):
    """NVFP4 (per-16 E4M3 scales) convenience wrapper: same kernel, ``recipe=(1, 1, 16)``."""
    fp8_fp4_mega_moe_v2(
        y, l1_weights, l2_weights, sym_buffer,
        shared_l1_weights, shared_l2_weights,
        cumulative_local_expert_recv_stats,
        recipe=(1, 1, 16),
        activation=activation, activation_clamp=activation_clamp,
        fast_math=fast_math, use_x_scales=use_x_scales,
        l1_alphas=l1_alphas, l2_alphas=l2_alphas, l2_act_scales=l2_act_scales,
        weight_layout=weight_layout, global_num_tokens=global_num_tokens,
        post_expert_norm=post_expert_norm,
        post_expert_norm_weight=post_expert_norm_weight,
        post_expert_norm_eps=post_expert_norm_eps,
        post_expert_norm_weight_first=post_expert_norm_weight_first,
    )


def get_block_m_for_mega_moe_v2(num_ranks: int, num_experts: int,
                                num_max_tokens_per_rank: int, num_tokens: int,
                                num_topk: int, mma_type: str = "fp8xfp4",
                                global_num_tokens: Optional[int] = None) -> int:
    """``BLOCK_M`` the v2 kernel will pick; callers need it to lay out shared-expert SFs."""
    _validate_global_num_tokens(global_num_tokens, num_ranks, num_max_tokens_per_rank)
    return int(_c().get_block_m_for_mega_moe(
        num_ranks, num_experts, num_max_tokens_per_rank, num_tokens, num_topk,
        mma_type, global_num_tokens))
