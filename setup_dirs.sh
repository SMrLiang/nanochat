#!/bin/bash

# Create recipe-specific cache directories and symlink shared data/tokenizer.
# bf16 uses nanochat_cache directly (already exists).
# All other recipes get their own dir with symlinks pointing at bf16's data.

BASE=/root/paddlejob/share-storage/gpfs/system-public/liangyiheng/nanochat_cache

for recipe in quartet_r1000 nvidia_r1000 scope_r1000 quartet_speed nvidia_speed scope_speed; do
    dir="${BASE}_${recipe}"
    mkdir -p "$dir"
    ln -sfn "$BASE/base_data" "$dir/base_data"
    ln -sfn "$BASE/tokenizer" "$dir/tokenizer"
    echo "Created $dir"
done

echo "Done. Symlinks created:"
for recipe in quartet_r1000 nvidia_r1000 scope_r1000 quartet_speed nvidia_speed scope_speed; do
    dir="${BASE}_${recipe}"
    echo "  $dir/base_data -> $(readlink "$dir/base_data")"
    echo "  $dir/tokenizer -> $(readlink "$dir/tokenizer")"
done
