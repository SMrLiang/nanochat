#!/bin/bash

# The $1000 tier of nanochat
# Designed to run end-to-end for $1000/24 ~= 41.6 hours on an 8XH100 node
# A bit sparser on comments, see speedrun.sh for more detail

# all the setup stuff
export OMP_NUM_THREADS=1

# 激活 fp4 conda 环境
source /root/miniconda3/bin/activate fp4
source /root/paddlejob/share-storage/gpfs/system-public/liangyiheng/env.sh

# Seed 支持
export NANOCHAT_SEED="${NANOCHAT_SEED:-42}"
echo "NANOCHAT_SEED is set to: $NANOCHAT_SEED"

# export NANOCHAT_BASE_DIR="$HOME/.cache/nanochat"
# 确保 NANOCHAT_BASE_DIR 正确设置（仅在未设置时使用默认值）
if [ -z "$NANOCHAT_BASE_DIR" ]; then
    export NANOCHAT_BASE_DIR="/root/paddlejob/share-storage/gpfs/system-public/liangyiheng/nanochat_cache"
fi
mkdir -p "$NANOCHAT_BASE_DIR"
echo "NANOCHAT_BASE_DIR is set to: $NANOCHAT_BASE_DIR"
export HF_DATASETS_CACHE="/root/paddlejob/share-storage/gpfs/system-public/liangyiheng/datasets"


# command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
# [ -d ".venv" ] || uv venv
# uv sync --extra gpu
# source .venv/bin/activate
export WANDB_RUN="${WANDB_RUN:-baseline_d32_s${NANOCHAT_SEED}}"
export WANDB_PROJECT="${WANDB_PROJECT:-nanochat_fp4_comparison}"
export WANDB_MODE="offline"  # 离线缓存，训练后执行 wandb sync 上传

if [ -z "$WANDB_RUN" ]; then
    WANDB_RUN=dummy
fi

# python -m nanochat.report reset
# 仅在文件不存在时才下载，避免 SSL 问题
if [ ! -f "$NANOCHAT_BASE_DIR/identity_conversations.jsonl" ]; then
    curl -L --no-check-certificate -x http://agent.baidu.com:8891 \
        -o $NANOCHAT_BASE_DIR/identity_conversations.jsonl \
        https://karpathy-public.s3.us-west-2.amazonaws.com/identity_conversations.jsonl
fi

# # train tokenizer on ~4B characters and kick off download of the rest for pretraining
# python -m nanochat.dataset -n 16
# # start downloading the rest of the shards for a total of 1200 (see below why 1200)
# python -m nanochat.dataset -n 1200 &
# # todo: download the rest of it
# if [ ! -d "$NANOCHAT_BASE_DIR/tokenizer" ]; then
#     python -m scripts.tok_train --max-chars=4000000000 --vocab-size=65536
#     python -m scripts.tok_eval
# fi

# Documenting my process for determining the hyperparameters for this run1000.sh script:
# We want a budget of approx. $1000 ~= 41.6 hours of 8XH100 compute
# 1) I guessed the model size for this to be about depth=32
# 2) Determine the device_batch_size that fits:
# Running the base_train.py script with --depth=32, I saw that --device-batch-size=16
# runs out of memory, but --device-batch-size=8 fits. Inspecting `nvidia-smi` during training,
# I saw all GPUs were at about 78/80GB VRAM, so it just barely fits and we have good MFU at ~50%.
# So the training script was running ok and showed:
# Vocab size: 65,536
# num_layers: 32
# model_dim: 2048
# num_heads: 16
# num_kv_heads: 16
# Tokens / micro-batch / rank: 8 x 2048 = 16,384
# Tokens / micro-batch: 131,072
# Total batch size 524,288 => gradient accumulation steps: 4
# Number of parameters: 1,879,048,192
# Estimated FLOPs per token: 1.207960e+10
# Calculated number of iterations from target data:param ratio: 71,680
# Total number of training tokens: 37,580,963,840
# Tokens : Params ratio: 20.00
# Total training FLOPs estimate: 4.539628e+20
# step 00004/71680 (0.01%) | loss: 8.813754 | lrm: 1.00 | dt: 1571.88ms | tok/sec: 83,385 | mfu: 50.92 | total time: 0.00m
# step 00005/71680 (0.01%) | loss: 8.488074 | lrm: 1.00 | dt: 1572.76ms | tok/sec: 83,338 | mfu: 50.89 | total time: 0.00m
# ...
# 3) validate that the runtime fits our budget:
# The training script uses the Chinchilla scaling law to compute-optimally set #tokens = 20 * #params. In particular:
# The script shows that we will be training for 71,680 steps, and each step takes 1.574s so:
# estimated time to train: 71,680 * 1.574s / 60 / 60 = 31.3 hours.
# This is OK, fits our budget, and leaves ~10 hours for midtraining and SFT and evals and maybe RL.
# It's possible that we might even fit depth=33 or depth=34, but for now let's go along with this.
# 4) The last thing to pay attention to is the amount of training data required for the run.
# The script above calculated that "Total number of training tokens: 37,580,963,840"
# The tok_eval.py script reports about ~4.8 chars/token on average for the default tokenizer settings.
# So ~38B tokens # ~4.8 chars/token = ~185B chars.
# Each data shard is ~250M chars, so we need ~185B / 250M ~= 740 shards.
# For safety, I bumped that up to 800 shards.
# The new DataLoader wastes about 35% of tokens to cropping, so 800 / (1 - 0.35) ~= 1200 shards are needed.
# => why up above I used -n 1200 when pre-downloading dataset shards.
# If we didn't have enough data, the training script would loop around and do multiple epochs over the same data,
# which would decrease model performance. Possibly 2, 3 or so epochs is ~ok, but certainly not ideal and at 10+ epochs we'd
# start to overfit hard.
# 5) That's it, everything else (e.g. the learning rates) is adjusted automatically by the training script.

# Number of processes/GPUs to use
NPROC_PER_NODE=8
MODEL_TAG="d32_seed${NANOCHAT_SEED}"

torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.base_train -- --depth=32 --target-param-data-ratio=20 --device-batch-size=8 --model-tag=$MODEL_TAG --run=$WANDB_RUN
torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.base_loss -- --model-tag=$MODEL_TAG
torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.base_eval -- --model-tag=$MODEL_TAG

# midtrain
# NOTE: ensure that we use the same device_batch_size here as the base training script.
torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.mid_train -- --device-batch-size=8 --model-tag=$MODEL_TAG --run=$WANDB_RUN
torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.chat_eval -- -i mid --model-tag=$MODEL_TAG

# sft
torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.chat_sft -- --model-tag=$MODEL_TAG --run=$WANDB_RUN
torchrun --standalone --nproc_per_node=$NPROC_PER_NODE -m scripts.chat_eval -- -i sft --model-tag=$MODEL_TAG

# generate final report
python -m nanochat.report generate

# talk to it
python -m scripts.chat_web
