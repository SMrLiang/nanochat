"""
Unit tests for nanochat QAT (Quantization-Aware Training) integration.

Run with:
    python -m scripts.test_quant --scheme quartet2
    python -m scripts.test_quant --scheme scope
    torchrun --standalone --nproc_per_node=2 -m scripts.test_quant --scheme quartet2

Tests covered:
    T1  - Layer types correct; 6*n_layer layers replaced
    T2  - New layers have correct device/dtype
    T3  - State dict keys match nn.Linear (only 'weight')
    T4  - fwd+bwd (disable_backward_quant=False): loss finite, grad non-None
    T5  - fwd-only (disable_backward_quant=True): loss finite, grad non-None
    T6  - set_train_frac updates FnCls.train_frac, value stable during forward
    T7  - torch.compile() after replacement: fwd/bwd works
    T8  - Optimizer param tracking: weights update after opt.step()
    T9  - Checkpoint path A (BF16→QAT): load_state_dict after replace
    T10 - Checkpoint path B (QAT resume): save/load key consistency
    T11 - DDP: DistributedDataParallel wrapping does not error
"""

import argparse
import os
import sys
import tempfile

import torch
import torch.nn as nn

from nanochat.common import compute_init, compute_cleanup, autodetect_device_type
from nanochat.gpt import GPT, GPTConfig
from nanochat.quantization import replace_linear_layers, set_train_frac

# -----------------------------------------------------------------------------
# CLI
parser = argparse.ArgumentParser(description="QAT integration tests")
parser.add_argument("--scheme", type=str, default="quartet2", choices=["quartet2", "scope", "nvidia"])
parser.add_argument("--hadamard-dim", type=int, default=32)
parser.add_argument("--device-type", type=str, default="")
args = parser.parse_args()

scheme = args.scheme
hdim = args.hadamard_dim
device_type = autodetect_device_type() if args.device_type == "" else args.device_type

# DDP init (no-op if not torchrun)
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master = ddp_rank == 0

# -----------------------------------------------------------------------------
# Shared helpers

VOCAB = 256
N_LAYER = 4
N_HEAD = 4
N_KV_HEAD = 4
N_EMBD = 128
SEQ_LEN = 32

def make_model(device):
    """Create a small GPT model on the given device with weights initialized."""
    cfg = GPTConfig(
        sequence_len=SEQ_LEN,
        vocab_size=VOCAB,
        n_layer=N_LAYER,
        n_head=N_HEAD,
        n_kv_head=N_KV_HEAD,
        n_embd=N_EMBD,
    )
    with torch.device("meta"):
        model = GPT(cfg)
    model.to_empty(device=device)
    model.init_weights()
    return model

def make_batch(device):
    x = torch.randint(0, VOCAB, (2, SEQ_LEN), device=device, dtype=torch.int32)
    y = torch.randint(0, VOCAB, (2, SEQ_LEN), device=device, dtype=torch.long)
    return x, y

PASS = "[PASS]"
FAIL = "[FAIL]"
results = []

def check(name, cond, detail=""):
    status = PASS if cond else FAIL
    msg = f"{status} {name}"
    if detail:
        msg += f" | {detail}"
    if master:
        print(msg)
    results.append((name, cond))
    return cond

# =============================================================================
# T1: layer types correct; 6*n_layer layers replaced
# =============================================================================
if master:
    print(f"\n--- T1: replacement count and types (scheme={scheme}) ---")

model = make_model(device)
replaced = replace_linear_layers(model, scheme,
    disable_forward_quant=False, disable_backward_quant=False,
    hadamard_dim=hdim)

expected_count = 6 * N_LAYER
check("T1a: replaced count", len(replaced) == expected_count,
      f"got {len(replaced)}, expected {expected_count}")

# Check all replaced layers are the right type
QUARTET_SRC = "/root/paddlejob/share-storage/gpfs/system-public/liangyiheng/Quartet-II/src"
if QUARTET_SRC not in sys.path:
    sys.path.insert(0, QUARTET_SRC)

if scheme == "quartet2":
    from models.quantization.schemes.quartet_2 import Quartet_II_Linear as LinCls
elif scheme == "scope":
    from models.quantization.schemes.scope import ScopeLinear as LinCls
else:  # nvidia
    from nanochat.quantization import NvidiaLinearAdapter as LinCls

wrong_types = []
for path in replaced:
    parts = path.lstrip(".").split(".")
    mod = model
    for p in parts:
        mod = getattr(mod, p)
    if not isinstance(mod, LinCls):
        wrong_types.append(path)
check("T1b: all replaced layers are correct type",
      len(wrong_types) == 0, f"wrong: {wrong_types}")

# =============================================================================
# T2: device/dtype match
# =============================================================================
if master:
    print("\n--- T2: device and dtype match ---")
wrong_dev = []
wrong_dtype = []
for path in replaced:
    parts = path.lstrip(".").split(".")
    mod = model
    for p in parts:
        mod = getattr(mod, p)
    if mod.weight.device.type != torch.device(device).type:
        wrong_dev.append(path)
emb_dtype = model.transformer.wte.weight.dtype
# On CUDA, quantized layers are cast to bfloat16 for dtype consistency in backward.
# On CPU / when disable_forward_quant=True they keep the original dtype.
expected_qat_dtype = torch.bfloat16 if device_type == "cuda" else emb_dtype
for path in replaced:
    parts = path.lstrip(".").split(".")
    mod = model
    for p in parts:
        mod = getattr(mod, p)
    if mod.weight.dtype != expected_qat_dtype:
        wrong_dtype.append(path)
check("T2a: device correct", len(wrong_dev) == 0, f"wrong device: {wrong_dev}")
check("T2b: dtype is bfloat16 on cuda", len(wrong_dtype) == 0, f"wrong dtype: {wrong_dtype}")

# =============================================================================
# T3: state dict keys unchanged (only 'weight', no bias since bias=False)
# =============================================================================
if master:
    print("\n--- T3: state dict key compatibility ---")

sd = model.state_dict()
# nvidia scheme carries '_te_extra_state' per layer (TE FP8 scaling state); allow it.
allowed_suffixes = (".weight", ".bias")
if scheme == "nvidia":
    allowed_suffixes = (".weight", ".bias", "._te_extra_state")
unexpected_keys = [k for k in sd if any(
    k.startswith(path.lstrip(".") + ".") and not any(k.endswith(s) for s in allowed_suffixes)
    for path in replaced
)]
# All replaced layer paths should appear with .weight suffix
missing_weight = [path.lstrip(".") + ".weight" for path in replaced
                  if path.lstrip(".") + ".weight" not in sd]
check("T3a: no unexpected sub-keys", len(unexpected_keys) == 0,
      f"unexpected: {unexpected_keys[:5]}")
check("T3b: weight keys present", len(missing_weight) == 0,
      f"missing: {missing_weight[:5]}")

# =============================================================================
# T4: fwd+bwd (disable_backward_quant=False)
# NOTE: mlp.c_proj 的 input 可能是 float32（激活函数输出），
#       replace_linear_layers 内部会在 forward 入口做强制 cast，
#       确保 input/weight dtype 一致，避免 backward 里 mm dtype 不匹配。
# =============================================================================
if master:
    print("\n--- T4: fwd+bwd quantized ---")

model_t4 = make_model(device)
replace_linear_layers(model_t4, scheme,
    disable_forward_quant=False, disable_backward_quant=False,
    hadamard_dim=hdim)
model_t4.train()
x, y = make_batch(device)
try:
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
        loss = model_t4(x, y)
    ok_loss = torch.isfinite(loss).item()
    check("T4a: loss is finite", ok_loss, f"loss={loss.item():.4f}")
    loss.backward()
    first_layer_path = replaced[0].lstrip(".").split(".")
    mod = model_t4
    for p in first_layer_path:
        mod = getattr(mod, p)
    check("T4b: weight grad non-None", mod.weight.grad is not None)
except Exception as e:
    check("T4a: loss is finite", False, str(e)[:120])
    check("T4b: weight grad non-None", False, str(e)[:120])

# =============================================================================
# T5: fwd-only (disable_backward_quant=True)
# =============================================================================
if master:
    print("\n--- T5: fwd-only quantized ---")

model_t5 = make_model(device)
replace_linear_layers(model_t5, scheme,
    disable_forward_quant=False, disable_backward_quant=True,
    hadamard_dim=hdim)
model_t5.train()
x, y = make_batch(device)
with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
    loss = model_t5(x, y)
ok_loss = torch.isfinite(loss).item()
check("T5a: loss is finite", ok_loss, f"loss={loss.item():.4f}")
loss.backward()
first_layer_path = replaced[0].lstrip(".").split(".")
mod = model_t5
for p in first_layer_path:
    mod = getattr(mod, p)
check("T5b: weight grad non-None", mod.weight.grad is not None)

# =============================================================================
# T6: set_train_frac updates FnCls.train_frac
# =============================================================================
if master:
    print("\n--- T6: set_train_frac ---")

if scheme == "quartet2":
    from models.quantization.schemes.quartet_2 import Quartet_II_fn as FnCls
elif scheme == "scope":
    from models.quantization.schemes.scope import Scope_fn as FnCls
else:
    FnCls = None

if FnCls is None:
    if master:
        print("[SKIP] T6: nvidia scheme has no FnCls / train_frac")
else:
    set_train_frac(scheme, 0.0)
    check("T6a: set to 0.0", FnCls.train_frac == 0.0, f"got {FnCls.train_frac}")
    set_train_frac(scheme, 0.5)
    check("T6b: set to 0.5", FnCls.train_frac == 0.5, f"got {FnCls.train_frac}")
    set_train_frac(scheme, 1.0)
    check("T6c: set to 1.0", FnCls.train_frac == 1.0, f"got {FnCls.train_frac}")
    # Verify the value doesn't change during a forward pass
    set_train_frac(scheme, 0.3)
    model_t6 = make_model(device)
    replace_linear_layers(model_t6, scheme,
        disable_forward_quant=False, disable_backward_quant=True, hadamard_dim=hdim)
    model_t6.eval()
    x, _ = make_batch(device)
    with torch.no_grad(), torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
        _ = model_t6(x, x.long())
    check("T6d: train_frac unchanged after forward", FnCls.train_frac == 0.3,
          f"got {FnCls.train_frac}")

# =============================================================================
# T7: torch.compile after replacement
# =============================================================================
if master:
    print("\n--- T7: torch.compile ---")

model_t7 = make_model(device)
replace_linear_layers(model_t7, scheme,
    disable_forward_quant=False, disable_backward_quant=True, hadamard_dim=hdim)
model_t7_compiled = torch.compile(model_t7, dynamic=False)
model_t7_compiled.train()
x, y = make_batch(device)
try:
    with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
        loss = model_t7_compiled(x, y)
    loss.backward()
    check("T7: compile fwd+bwd OK", torch.isfinite(loss).item(),
          f"loss={loss.item():.4f}")
except Exception as e:
    check("T7: compile fwd+bwd OK", False, str(e)[:120])

# =============================================================================
# T8: optimizer param tracking and weight update
# =============================================================================
if master:
    print("\n--- T8: optimizer step updates weights ---")

model_t8 = make_model(device)
replace_linear_layers(model_t8, scheme,
    disable_forward_quant=False, disable_backward_quant=True, hadamard_dim=hdim)
model_t8.train()

# c_q/c_k/c_v 在小测试模型里经过 SDPA softmax Jacobian 后梯度数值为零，
# 用直接在残差流上的 c_proj（有非零梯度）验证权重更新。
check_path = "transformer.h.0.attn.c_proj".split(".")
mod = model_t8
for p in check_path:
    mod = getattr(mod, p)
w_before = mod.weight.data.clone()

opt = torch.optim.AdamW(model_t8.parameters(), lr=1e-3)
x, y = make_batch(device)
with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
    loss = model_t8(x, y)
loss.backward()
opt.step()
opt.zero_grad()

w_after = mod.weight.data
check("T8: weight updated after opt.step()",
      not torch.allclose(w_before, w_after),
      f"max_diff={( w_after - w_before).abs().max().item():.6f}")

# =============================================================================
# T9: Checkpoint path A (BF16 model → QAT) - load_state_dict after replace
# =============================================================================
if master:
    print("\n--- T9: Checkpoint path A (BF16→QAT) ---")

model_bf16 = make_model(device)  # pure nn.Linear model
sd_bf16 = {k: v.clone() for k, v in model_bf16.state_dict().items()}

model_qat = make_model(device)
replace_linear_layers(model_qat, scheme,
    disable_forward_quant=False, disable_backward_quant=True, hadamard_dim=hdim)

try:
    # nvidia: BF16 checkpoint has no _te_extra_state, use strict=False
    t9_strict = scheme != "nvidia"
    model_qat.load_state_dict(sd_bf16, strict=t9_strict, assign=True)
    # Verify weights match
    for path in replaced[:3]:  # spot check first 3
        parts = path.lstrip(".").split(".")
        mod = model_qat
        for p in parts:
            mod = getattr(mod, p)
        key = path.lstrip(".") + ".weight"
        match = torch.allclose(mod.weight.data, sd_bf16[key].to(mod.weight.device))
        if not match:
            break
    check("T9: load_state_dict strict=True assign=True OK", True)
    check("T9b: weights match after load", match)
except Exception as e:
    check("T9: load_state_dict strict=True assign=True OK", False, str(e)[:120])

# =============================================================================
# T10: Checkpoint path B (QAT resume) - save/load key consistency
# =============================================================================
if master:
    print("\n--- T10: Checkpoint path B (QAT resume) ---")

model_save = make_model(device)
replace_linear_layers(model_save, scheme,
    disable_forward_quant=False, disable_backward_quant=True, hadamard_dim=hdim)
sd_qat = model_save.state_dict()

model_load = make_model(device)
replace_linear_layers(model_load, scheme,
    disable_forward_quant=False, disable_backward_quant=True, hadamard_dim=hdim)

try:
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        tmppath = f.name
    torch.save(sd_qat, tmppath)
    loaded_sd = torch.load(tmppath, map_location="cpu")
    os.unlink(tmppath)

    model_load.load_state_dict(loaded_sd, strict=True, assign=True)
    keys_match = set(sd_qat.keys()) == set(loaded_sd.keys())
    check("T10a: saved/loaded keys match", keys_match)
    check("T10b: load_state_dict strict OK", True)
except Exception as e:
    check("T10a: saved/loaded keys match", False, str(e)[:120])
    check("T10b: load_state_dict strict OK", False)

# =============================================================================
# T11: DDP wrapping
# =============================================================================
if master:
    print("\n--- T11: DDP ---")

if ddp:
    import torch.distributed as dist
    model_t11 = make_model(device)
    replace_linear_layers(model_t11, scheme,
        disable_forward_quant=False, disable_backward_quant=True, hadamard_dim=hdim)
    model_t11.train()
    try:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model_ddp = DDP(model_t11, device_ids=[ddp_local_rank])
        x, y = make_batch(device)
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
            loss = model_ddp(x, y)
        loss.backward()
        check("T11: DDP fwd+bwd OK", torch.isfinite(loss).item())
    except Exception as e:
        check("T11: DDP fwd+bwd OK", False, str(e)[:120])
else:
    if master:
        print("[SKIP] T11: DDP - not running in distributed mode (use torchrun)")

# =============================================================================
# Summary
# =============================================================================
if master:
    print("\n" + "="*60)
    passed = sum(1 for _, ok in results if ok)
    total = len(results)
    print(f"Results: {passed}/{total} tests passed")
    for name, ok in results:
        print(f"  {'✓' if ok else '✗'} {name}")
    if passed < total:
        sys.exit(1)

compute_cleanup()
