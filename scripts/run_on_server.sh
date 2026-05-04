#!/bin/bash
# Run Dual-GRPO experiments on Chen server (inside screen session)
# Usage: screen -S dual_grpo && bash scripts/run_on_server.sh

set -e

export PYTHONPATH=/data/chenhongrui/dual-grpo:$PYTHONPATH
PYTHON="/data/anaconda3/envs/med_rec/bin/python"
cd /data/chenhongrui/dual-grpo

# Monkey-patch for offline tokenizer loading
export TRANSFORMERS_OFFLINE=0  # We have cached models

# Use Qwen2.5-0.5B-Instruct (cached locally)
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"

NUM_STEPS=500
GROUP_SIZE=4
BATCH_SIZE=2
SEEDS=(42 123 456)

echo "========================================"
echo " Dual-GRPO Experiments on Server"
echo " Model: $MODEL"
echo " Steps: $NUM_STEPS, G=$GROUP_SIZE"
echo "========================================"

# GPU allocation: use GPU 0 by default
export CUDA_VISIBLE_DEVICES=0

# Run 1: GRPO baseline (no SSR)
for SEED in "${SEEDS[@]}"; do
    echo ""
    echo ">>> GRPO baseline, seed=$SEED"
    $PYTHON -m src.dual_grpo_trainer \
        --model "$MODEL" \
        --no-ssr \
        --group-size $GROUP_SIZE \
        --batch-size $BATCH_SIZE \
        --num-steps $NUM_STEPS \
        --device cuda \
        --output-dir outputs/grpo_baseline/seed_$SEED \
        --seed $SEED
done

# Run 2: Dual-GRPO MLP SSR
for SEED in "${SEEDS[@]}"; do
    echo ""
    echo ">>> Dual-GRPO (MLP), seed=$SEED"
    $PYTHON -m src.dual_grpo_trainer \
        --model "$MODEL" \
        --use-ssr \
        --ssr-strategy mlp \
        --group-size $GROUP_SIZE \
        --batch-size $BATCH_SIZE \
        --num-steps $NUM_STEPS \
        --device cuda \
        --output-dir outputs/dual_grpo_mlp/seed_$SEED \
        --seed $SEED
done

# Run 3: Dual-GRPO VQ SSR
for SEED in "${SEEDS[@]}"; do
    echo ""
    echo ">>> Dual-GRPO (VQ), seed=$SEED"
    $PYTHON -m src.dual_grpo_trainer \
        --model "$MODEL" \
        --use-ssr \
        --ssr-strategy vq \
        --group-size $GROUP_SIZE \
        --batch-size $BATCH_SIZE \
        --num-steps $NUM_STEPS \
        --device cuda \
        --output-dir outputs/dual_grpo_vq/seed_$SEED \
        --seed $SEED
done

# Run 4: KEY HYPOTHESIS - Dual-GRPO G=2 vs GRPO G=4
for SEED in "${SEEDS[@]}"; do
    echo ""
    echo ">>> GRPO baseline G=2, seed=$SEED"
    $PYTHON -m src.dual_grpo_trainer \
        --model "$MODEL" \
        --no-ssr \
        --group-size 2 \
        --batch-size $BATCH_SIZE \
        --num-steps $NUM_STEPS \
        --device cuda \
        --output-dir outputs/grpo_g2/seed_$SEED \
        --seed $SEED
done

for SEED in "${SEEDS[@]}"; do
    echo ""
    echo ">>> Dual-GRPO G=2 (MLP), seed=$SEED"
    $PYTHON -m src.dual_grpo_trainer \
        --model "$MODEL" \
        --use-ssr \
        --ssr-strategy mlp \
        --group-size 2 \
        --batch-size $BATCH_SIZE \
        --num-steps $NUM_STEPS \
        --device cuda \
        --output-dir outputs/dual_grpo_g2/seed_$SEED \
        --seed $SEED
done

echo ""
echo "========================================"
echo " All experiments complete!"
echo "========================================"

# Analyze
$PYTHON scripts/analyze_comparison.py --results-dir outputs
