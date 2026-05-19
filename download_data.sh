#!/bin/bash
# 持续下载 fineweb-edu 数据分片，网络断了自动重试，直到达到目标数量

export NANOCHAT_BASE_DIR="/root/paddlejob/share-storage/gpfs/system-public/liangyiheng/nanochat_cache"
DATA_DIR="$NANOCHAT_BASE_DIR/base_data"
TARGET=${1:-1200}   # 目标分片数，默认 1200，可通过参数覆盖
WORKERS=${2:-32}    # 并发数，默认 32

echo "Target: $TARGET shards, Workers: $WORKERS"
echo "Data dir: $DATA_DIR"

while true; do
    count=$(ls "$DATA_DIR"/*.parquet 2>/dev/null | wc -l)
    echo "[$(date '+%H:%M:%S')] Current shards: $count / $TARGET"

    if [ "$count" -ge "$TARGET" ]; then
        echo "Done! $count shards downloaded."
        break
    fi

    python -m nanochat.dataset -n "$TARGET" -w "$WORKERS"

    sleep 10
done
