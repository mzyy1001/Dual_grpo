#!/bin/bash
# Run comparison experiments: Dual-GRPO vs text-only GRPO baseline
# Deploy to Chen server: scp -i ~/.ssh/id_server_chen -P 2222 -r ~/auto-research/dual-grpo chenhongrui@122.225.39.134:/data/chenhongrui/

set -e

MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
DATASET="${DATASET:-}"
EVAL_DATASET="${EVAL_DATASET:-}"
NUM_STEPS="${NUM_STEPS:-500}"
GROUP_SIZE="${GROUP_SIZE:-4}"
BATCH_SIZE="${BATCH_SIZE:-2}"
DEVICE="${DEVICE:-cuda}"
OUTPUT_BASE="${OUTPUT_BASE:-outputs}"

# Seeds for reproducibility
SEEDS=(42 123 456)

echo "========================================"
echo " Dual-GRPO vs GRPO Comparison"
echo "========================================"
echo "Model: $MODEL"
echo "Steps: $NUM_STEPS, G=$GROUP_SIZE, B=$BATCH_SIZE"
echo "Seeds: ${SEEDS[*]}"
echo "========================================"

# Experiment 1: Text-only GRPO baseline (no SSR)
for SEED in "${SEEDS[@]}"; do
    echo ""
    echo "--- GRPO baseline (no SSR), seed=$SEED ---"
    python -m src.dual_grpo_trainer \
        --model "$MODEL" \
        --no-ssr \
        --group-size "$GROUP_SIZE" \
        --batch-size "$BATCH_SIZE" \
        --num-steps "$NUM_STEPS" \
        --dataset "$DATASET" \
        --eval-dataset "$EVAL_DATASET" \
        --device "$DEVICE" \
        --output-dir "$OUTPUT_BASE/grpo_baseline/seed_$SEED" \
        --seed "$SEED"
done

# Experiment 2: Dual-GRPO with MLP SSR (default)
for SEED in "${SEEDS[@]}"; do
    echo ""
    echo "--- Dual-GRPO (MLP SSR), seed=$SEED ---"
    python -m src.dual_grpo_trainer \
        --model "$MODEL" \
        --use-ssr \
        --ssr-strategy mlp \
        --ssr-dim 64 \
        --n-ssr-tokens 2 \
        --group-size "$GROUP_SIZE" \
        --batch-size "$BATCH_SIZE" \
        --num-steps "$NUM_STEPS" \
        --dataset "$DATASET" \
        --eval-dataset "$EVAL_DATASET" \
        --device "$DEVICE" \
        --output-dir "$OUTPUT_BASE/dual_grpo_mlp/seed_$SEED" \
        --seed "$SEED"
done

# Experiment 3: Dual-GRPO with VQ SSR
for SEED in "${SEEDS[@]}"; do
    echo ""
    echo "--- Dual-GRPO (VQ SSR), seed=$SEED ---"
    python -m src.dual_grpo_trainer \
        --model "$MODEL" \
        --use-ssr \
        --ssr-strategy vq \
        --ssr-dim 64 \
        --n-ssr-tokens 2 \
        --group-size "$GROUP_SIZE" \
        --batch-size "$BATCH_SIZE" \
        --num-steps "$NUM_STEPS" \
        --dataset "$DATASET" \
        --eval-dataset "$EVAL_DATASET" \
        --device "$DEVICE" \
        --output-dir "$OUTPUT_BASE/dual_grpo_vq/seed_$SEED" \
        --seed "$SEED"
done

# Experiment 4: Dual-GRPO with Autoencoder SSR
for SEED in "${SEEDS[@]}"; do
    echo ""
    echo "--- Dual-GRPO (Autoencoder SSR), seed=$SEED ---"
    python -m src.dual_grpo_trainer \
        --model "$MODEL" \
        --use-ssr \
        --ssr-strategy autoencoder \
        --ssr-dim 64 \
        --n-ssr-tokens 2 \
        --group-size "$GROUP_SIZE" \
        --batch-size "$BATCH_SIZE" \
        --num-steps "$NUM_STEPS" \
        --dataset "$DATASET" \
        --eval-dataset "$EVAL_DATASET" \
        --device "$DEVICE" \
        --output-dir "$OUTPUT_BASE/dual_grpo_ae/seed_$SEED" \
        --seed "$SEED"
done

# Experiment 5: Dual-GRPO with reduced group size (G=2 instead of G=4)
# Tests key hypothesis: SSR allows fewer rollouts
for SEED in "${SEEDS[@]}"; do
    echo ""
    echo "--- Dual-GRPO (MLP, G=2), seed=$SEED ---"
    python -m src.dual_grpo_trainer \
        --model "$MODEL" \
        --use-ssr \
        --ssr-strategy mlp \
        --group-size 2 \
        --batch-size "$BATCH_SIZE" \
        --num-steps "$NUM_STEPS" \
        --dataset "$DATASET" \
        --eval-dataset "$EVAL_DATASET" \
        --device "$DEVICE" \
        --output-dir "$OUTPUT_BASE/dual_grpo_mlp_g2/seed_$SEED" \
        --seed "$SEED"
done

# Experiment 6: GRPO baseline with G=2 (to compare with Dual-GRPO G=2)
for SEED in "${SEEDS[@]}"; do
    echo ""
    echo "--- GRPO baseline (G=2), seed=$SEED ---"
    python -m src.dual_grpo_trainer \
        --model "$MODEL" \
        --no-ssr \
        --group-size 2 \
        --batch-size "$BATCH_SIZE" \
        --num-steps "$NUM_STEPS" \
        --dataset "$DATASET" \
        --eval-dataset "$EVAL_DATASET" \
        --device "$DEVICE" \
        --output-dir "$OUTPUT_BASE/grpo_baseline_g2/seed_$SEED" \
        --seed "$SEED"
done

echo ""
echo "========================================"
echo " All experiments complete!"
echo "========================================"
echo " Analyze with: python scripts/analyze_comparison.py --results-dir $OUTPUT_BASE"
