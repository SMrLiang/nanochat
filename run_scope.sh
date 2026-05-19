#!/bin/bash
# scope QAT recipe - run1000 production
# Launch: screen -S run_scope bash run_scope.sh

# Fix CUDA library path conflicts (mixed cublas/TF32 API issue)
unset LD_LIBRARY_PATH
unset CUDA_HOME
unset CUDA_PATH
export LD_LIBRARY_PATH="/root/miniconda3/envs/fp4/lib/python3.11/site-packages/nvidia/cu13/lib"
export NANOCHAT_USE_SDPA=1  # Force use SDPA fallback (FA3 not available on B30)

export NANOCHAT_BASE_DIR="/root/paddlejob/share-storage/gpfs/system-public/liangyiheng/nanochat_cache_scope_r1000"
export WANDB_RUN="scope_d32"
export WANDB_PROJECT="nanochat_fp4_comparison"
# WANDB_MODE not set: defaults to online, each run gets a unique ID

export OMP_NUM_THREADS=1
export HF_DATASETS_CACHE="/root/paddlejob/share-storage/gpfs/system-public/liangyiheng/datasets"

source /root/miniconda3/bin/activate fp4
source /root/paddlejob/share-storage/gpfs/system-public/liangyiheng/env.sh

cd /root/paddlejob/share-storage/gpfs/system-public/liangyiheng/nanochat
mkdir -p "$NANOCHAT_BASE_DIR"

# Number of processes/GPUs
NPROC=8

# ============================================================
# 量化配置（scope）- 可按需修改
# sr_hadamard=true 是 ScopeLinear 默认值，无需额外 CLI 参数
# ============================================================
QUANT_SCHEME="scope"
QUANT_HADAMARD_DIM=128
QUANT_FOUR_OVER_SIX=false
QUANT_GRID_SEARCH=true       # grid_search=true
QUANT_USE_SR_BACKWARD=true   # use_sr_backward=true
QUANT_SR_TO_EDEN_FRAC=1.0    # 全程 SR
# ============================================================

QUANT_ARGS="--quant-scheme $QUANT_SCHEME --quant-hadamard-dim $QUANT_HADAMARD_DIM"
[ "$QUANT_FOUR_OVER_SIX"   = "true" ] && QUANT_ARGS="$QUANT_ARGS --quant-four-over-six"
[ "$QUANT_GRID_SEARCH"     = "true" ] && QUANT_ARGS="$QUANT_ARGS --quant-grid-search"
[ "$QUANT_USE_SR_BACKWARD" = "true" ] && QUANT_ARGS="$QUANT_ARGS --quant-use-sr-backward"
[ "$QUANT_SR_TO_EDEN_FRAC" != "0.0" ] && QUANT_ARGS="$QUANT_ARGS --quant-sr-to-eden-frac $QUANT_SR_TO_EDEN_FRAC"

# Download identity conversations if not present
if [ ! -f "$NANOCHAT_BASE_DIR/identity_conversations.jsonl" ]; then
    curl -L --no-check-certificate -x http://agent.baidu.com:8891 \
        -o $NANOCHAT_BASE_DIR/identity_conversations.jsonl \
        https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl
fi

python -m nanochat.report reset

# base pretraining (fwd+bwd quant, disable_backward_quant=False)
torchrun --standalone --nproc_per_node=$NPROC -m scripts.base_train -- \
    --depth=32 --target-param-data-ratio=20 --device-batch-size=8 \
    --save-every 5000 --run=$WANDB_RUN $QUANT_ARGS
# torchrun --standalone --nproc_per_node=$NPROC -m scripts.base_loss
# torchrun --standalone --nproc_per_node=$NPROC -m scripts.base_eval

# # midtraining (fwd-only quant, disable_backward_quant=True in mid_train.py)
# torchrun --standalone --nproc_per_node=$NPROC -m scripts.mid_train -- \
#     --device-batch-size=8 --run=$WANDB_RUN $QUANT_ARGS
# torchrun --standalone --nproc_per_node=$NPROC -m scripts.chat_eval -- -i mid

# # SFT (fwd-only quant, disable_backward_quant=True in chat_sft.py)
# torchrun --standalone --nproc_per_node=$NPROC -m scripts.chat_sft -- \
#     --run=$WANDB_RUN $QUANT_ARGS
# torchrun --standalone --nproc_per_node=$NPROC -m scripts.chat_eval -- -i sft

# # generate final report
# python -m nanochat.report generate

# # talk to it
# python -m scripts.chat_web
