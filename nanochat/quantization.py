"""
Quantization-Aware Training (QAT) support for nanochat.

Provides utilities to replace nn.Linear layers in the transformer backbone
with quantized counterparts (Quartet-II, Scope, or NvidiaLinear/TE FP4), and
to update the SR→EDEN switching fraction at each training step.

Usage (in each training script, after init_weights(), before torch.compile()):

    from nanochat.quantization import replace_linear_layers, set_train_frac

    replace_linear_layers(model, args.quant_scheme,
        disable_forward_quant=False,
        disable_backward_quant=False,   # True for mid_train/sft/rl
        hadamard_dim=args.quant_hadamard_dim,
        **quant_kwargs)

    # Then in the training loop, at the top of each step (before forward):
    set_train_frac(args.quant_scheme, step / num_iterations)
"""

import sys
import torch
import torch.nn as nn
from typing import List

QUARTET_SRC = "/root/paddlejob/share-storage/gpfs/system-public/liangyiheng/Quartet-II/src"


def _ensure_path():
    if QUARTET_SRC not in sys.path:
        sys.path.insert(0, QUARTET_SRC)


class NvidiaLinearAdapter(nn.Module):
    """Wraps NvidiaLinear to expose a state_dict compatible with nn.Linear.

    NvidiaLinear stores weights inside self.linear (te.Linear), so its
    state_dict keys are 'linear.weight' / 'linear.bias'.  This adapter
    remaps those keys to 'weight' / 'bias' via state_dict hooks so that
    checkpoints saved with plain nn.Linear can be loaded with assign=True,
    and vice-versa, without any key translation at the call site.
    """

    def __init__(self, in_features, out_features, bias=False,
                 hadamard_dim=16, disable_forward_quant=False,
                 disable_backward_quant=False, **extra_kwargs):
        super().__init__()
        _ensure_path()
        from models.quantization.schemes.nvidia import NvidiaLinear
        self._inner = NvidiaLinear(
            in_features, out_features, bias=bias,
            hadamard_dim=hadamard_dim,
            disable_forward_quant=disable_forward_quant,
            disable_backward_quant=disable_backward_quant,
            **extra_kwargs,
        )
        self.in_features = in_features
        self.out_features = out_features
        self._register_state_dict_hook(NvidiaLinearAdapter._sd_save_hook)
        self._register_load_state_dict_pre_hook(NvidiaLinearAdapter._sd_load_hook)

    def forward(self, x):
        return self._inner(x.to(self.weight.dtype))

    @property
    def weight(self):
        return self._inner.linear.weight

    @property
    def bias(self):
        return self._inner.linear.bias

    @staticmethod
    def _sd_save_hook(module, state_dict, prefix, local_metadata, **kwargs):
        """Remap '_inner.linear.*' keys to flat keys under prefix on save.

        Mapping applied:
            prefix + '_inner.linear.weight'       -> prefix + 'weight'
            prefix + '_inner.linear.bias'         -> prefix + 'bias'
            prefix + '_inner.linear._extra_state' -> prefix + '_te_extra_state'
        """
        old_w = prefix + '_inner.linear.weight'
        old_b = prefix + '_inner.linear.bias'
        old_es = prefix + '_inner.linear._extra_state'
        if old_w in state_dict:
            state_dict[prefix + 'weight'] = state_dict.pop(old_w)
        if old_b in state_dict:
            state_dict[prefix + 'bias'] = state_dict.pop(old_b)
        if old_es in state_dict:
            state_dict[prefix + '_te_extra_state'] = state_dict.pop(old_es)
        return state_dict

    @staticmethod
    def _sd_load_hook(state_dict, prefix, local_metadata, strict,
                      missing_keys, unexpected_keys, error_msgs):
        """Reverse remap on load: flat keys -> '_inner.linear.*' keys."""
        src_w = prefix + 'weight'
        src_b = prefix + 'bias'
        src_es = prefix + '_te_extra_state'
        if src_w in state_dict:
            state_dict[prefix + '_inner.linear.weight'] = state_dict.pop(src_w)
        if src_b in state_dict:
            state_dict[prefix + '_inner.linear.bias'] = state_dict.pop(src_b)
        if src_es in state_dict:
            state_dict[prefix + '_inner.linear._extra_state'] = state_dict.pop(src_es)


def _get_classes(scheme: str):
    """Return (LinearClass, FnClass). FnClass is None for 'nvidia'."""
    _ensure_path()
    if scheme == "quartet2":
        from models.quantization.schemes.quartet_2 import Quartet_II_Linear, Quartet_II_fn
        return Quartet_II_Linear, Quartet_II_fn
    elif scheme == "scope":
        from models.quantization.schemes.scope import ScopeLinear, Scope_fn
        return ScopeLinear, Scope_fn
    elif scheme == "nvidia":
        return NvidiaLinearAdapter, None
    else:
        raise ValueError(f"Unknown quant scheme: {scheme!r}. Choose 'none', 'quartet2', 'scope', or 'nvidia'.")


# Only replace nn.Linear modules under these sub-paths (exact suffix match).
# This covers all attn and mlp projections inside transformer.h.* blocks,
# and excludes lm_head and the embedding layer.
_REPLACE_SUBPATHS = (
    ".attn.c_q",
    ".attn.c_k",
    ".attn.c_v",
    ".attn.c_proj",
    ".mlp.c_fc",
    ".mlp.c_proj",
)


def replace_linear_layers(
    model: nn.Module,
    scheme: str,
    disable_forward_quant: bool = False,
    disable_backward_quant: bool = False,
    hadamard_dim: int = 32,
    **extra_kwargs,
) -> List[str]:
    """Replace transformer.h.* attn/mlp Linear layers with quantized linear.

    Must be called after model.init_weights() and before torch.compile().
    Returns the list of replaced module paths (also printed to stdout).

    Args:
        model: The GPT model instance.
        scheme: 'none' | 'quartet2' | 'scope' | 'nvidia'.
        disable_forward_quant: If True, forward pass uses full-precision.
        disable_backward_quant: If True, backward pass uses full-precision
            (recommended for mid_train / sft / rl).
        hadamard_dim: Hadamard matrix dimension (default 32).
        **extra_kwargs: Additional kwargs forwarded to the LinearClass constructor
            (e.g. delayed_amax, four_over_six, grid_search, use_sr_backward,
            sr_to_eden_frac, sr_hadamard). Ignored for 'nvidia' scheme.
    """
    if scheme == "none":
        return []

    LinCls, FnCls = _get_classes(scheme)

    if scheme == "nvidia":
        extra_kwargs = {}   # NvidiaLinear does not accept quartet2/scope kwargs
        ActualCls = LinCls  # NvidiaLinearAdapter.forward already casts input
    else:
        # 子类：在 forward 入口把 input cast 到 weight.dtype。
        # 原因：mlp.c_proj 的 input 来自 GELU/SiLU 激活输出，autocast 不总覆盖，
        # 可能是 float32；weight 是 bf16；导致 backward 里 mm dtype 不匹配。
        class _CastInputLinear(LinCls):
            def forward(self, x):
                return super().forward(x.to(self.weight.dtype))
        ActualCls = _CastInputLinear

    replaced: List[str] = []

    def _replace_children(parent: nn.Module, parent_path: str):
        for name, child in list(parent.named_children()):
            full_path = f"{parent_path}.{name}" if parent_path else name
            if isinstance(child, nn.Linear):
                # Only replace modules whose path ends with a whitelisted suffix
                if not any(full_path.endswith(s) for s in _REPLACE_SUBPATHS):
                    continue
                new_layer = ActualCls(
                    in_features=child.in_features,
                    out_features=child.out_features,
                    bias=child.bias is not None,
                    hadamard_dim=hadamard_dim,
                    disable_forward_quant=disable_forward_quant,
                    disable_backward_quant=disable_backward_quant,
                    **extra_kwargs,
                )
                new_layer = new_layer.to(
                    device=child.weight.device,
                    dtype=child.weight.dtype,
                )
                # Quartet_II / Scope backward kernels require weight and grad to
                # have the same dtype. nanochat trains with autocast(bfloat16),
                # so the grad will be bfloat16.  Cast the layer to bfloat16 on
                # CUDA to ensure dtype consistency in the backward pass.
                if child.weight.device.type == "cuda" and not disable_forward_quant:
                    new_layer = new_layer.to(dtype=torch.bfloat16)
                with torch.no_grad():
                    new_layer.weight.data.copy_(child.weight.data)
                    if child.bias is not None:
                        new_layer.bias.data.copy_(child.bias.data)
                setattr(parent, name, new_layer)
                replaced.append(full_path)
            else:
                _replace_children(child, full_path)

    _replace_children(model, "")

    # Initialize hadamard_matrix on the FnClass if not yet done.
    # The LinearClass __init__ tries to init on "cuda", but if the model is
    # already on a specific device we re-init here to be safe.
    # Skip for nvidia scheme (FnCls is None).
    if FnCls is not None and getattr(FnCls, "hadamard_matrix", None) is None:
        _ensure_path()
        from models.quantization.schemes.quartet_2 import get_hadamard_matrix
        device = next(model.parameters()).device
        FnCls.hadamard_matrix = get_hadamard_matrix(
            hadamard_dim, device=device, dtype=torch.float32
        )

    print(f"[quantization] scheme={scheme!r} | replaced {len(replaced)} layers: {replaced}")
    return replaced


def set_train_frac(scheme: str, frac: float) -> None:
    """Update the SR→EDEN switching fraction on the Fn class.

    Call this at the *start* of each training step (before the forward pass).
    The value goes from 0.0 at step 0 to 1.0 at the last step.

    Args:
        scheme: 'none' | 'quartet2' | 'scope' | 'nvidia'.
        frac: Current training progress in [0.0, 1.0].
    """
    if scheme in ("none", "nvidia"):
        return
    _, FnCls = _get_classes(scheme)
    FnCls.train_frac = frac
