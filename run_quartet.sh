#!/bin/bash
# quartet2 QAT recipe - run1000 production
# Launch: screen -S run_quartet bash run_quartet.sh

# Fix CUDA library path conflicts (mixed cublas/TF32 API issue)
unset LD_LIBRARY_PATH
unset CUDA_HOME
unset CUDA_PATH
export LD_LIBRARY_PATH="/root/miniconda3/envs/fp4/lib/python3.11/site-packages/nvidia/cu13/lib"
export NANOCHAT_USE_SDPA=1  # Force use SDPA fallback (FA3 not available on B30)

export NANOCHAT_BASE_DIR="/root/paddlejob/share-storage/gpfs/system-public/liangyiheng/nanochat_cache_quartet_r1000"
export WANDB_PROJECT="nanochat_fp4_comparison"
# WANDB_MODE not set: defaults to online, each run gets a unique ID

export OMP_NUM_THREADS=1
export HF_DATASETS_CACHE="/root/paddlejob/share-storage/gpfs/system-public/liangyiheng/datasets"

source /root/miniconda3/bin/activate fp4
source /root/paddlejob/share-storage/gpfs/system-public/liangyiheng/env.sh

# Seed 支持
export NANOCHAT_SEED="${NANOCHAT_SEED:-42}"
echo "NANOCHAT_SEED is set to: $NANOCHAT_SEED"

cd /root/paddlejob/share-storage/gpfs/system-public/liangyiheng/nanochat
mkdir -p "$NANOCHAT_BASE_DIR"

# Number of processes/GPUs
NPROC=8
MODEL_TAG="d32_seed${NANOCHAT_SEED}"
export WANDB_RUN="${WANDB_RUN:-quartet2_d32_s${NANOCHAT_SEED}}"

# ============================================================
# 量化配置（quartet2）- 可按需修改
# ============================================================
QUANT_SCHEME="quartet2"
QUANT_HADAMARD_DIM=128
QUANT_FOUR_OVER_SIX=true    # 4/6 quantization
QUANT_GRID_SEARCH=false
QUANT_USE_SR_BACKWARD=false
QUANT_SR_TO_EDEN_FRAC=0.0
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
    --save-every 5000 --model-tag=$MODEL_TAG --run=$WANDB_RUN $QUANT_ARGS
# torchrun --standalone --nproc_per_node=$NPROC -m scripts.base_loss -- --model-tag=$MODEL_TAG
# torchrun --standalone --nproc_per_node=$NPROC -m scripts.base_eval -- --model-tag=$MODEL_TAG

# # midtraining (fwd-only quant, disable_backward_quant=True in mid_train.py)
# torchrun --standalone --nproc_per_node=$NPROC -m scripts.mid_train -- \
#     --device-batch-size=8 --model-tag=$MODEL_TAG --run=$WANDB_RUN $QUANT_ARGS
# torchrun --standalone --nproc_per_node=$NPROC -m scripts.chat_eval -- -i mid --model-tag=$MODEL_TAG

# # SFT (fwd-only quant, disable_backward_quant=True in chat_sft.py)
# torchrun --standalone --nproc_per_node=$NPROC -m scripts.chat_sft -- \
#     --model-tag=$MODEL_TAG --run=$WANDB_RUN $QUANT_ARGS
# torchrun --standalone --nproc_per_node=$NPROC -m scripts.chat_eval -- -i sft --model-tag=$MODEL_TAG

# # generate final report
# python -m nanochat.report generate

# # talk to it
# python -m scripts.chat_web
