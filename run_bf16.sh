#!/bin/bash
# bf16 baseline - run1000 production
# Uses the original nanochat_cache directly (tokenizer already trained)
# Launch: screen -S run_bf16 bash run_bf16.sh

# Fix CUDA library path conflicts (mixed cublas/TF32 API issue)
unset LD_LIBRARY_PATH
unset CUDA_HOME
unset CUDA_PATH
export LD_LIBRARY_PATH="/root/miniconda3/envs/fp4/lib/python3.11/site-packages/nvidia/cu13/lib"
export NANOCHAT_USE_SDPA=1  # Force use SDPA fallback (FA3 not available on B30)

export NANOCHAT_BASE_DIR="/root/paddlejob/share-storage/gpfs/system-public/liangyiheng/nanochat_cache"
export WANDB_RUN="bf16_d32"
export WANDB_PROJECT="nanochat_fp4_comparison"

cd /root/paddlejob/share-storage/gpfs/system-public/liangyiheng/nanochat
source /root/paddlejob/share-storage/gpfs/system-public/liangyiheng/env.sh
bash run1000.sh
