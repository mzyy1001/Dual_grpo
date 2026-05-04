#!/bin/bash
# Deploy Dual-GRPO project to Chen server and run experiments
# Usage: bash scripts/deploy_to_server.sh

set -e

SERVER="chenhongrui@122.225.39.134"
PORT=2222
KEY="$HOME/.ssh/id_server_chen"
REMOTE_DIR="/data/chenhongrui/dual-grpo"
CONDA_PYTHON="/data/anaconda3/envs/med_rec/bin/python"

echo "=== Deploying Dual-GRPO to Chen server ==="

# 1. Create remote directory
ssh -i "$KEY" -p "$PORT" "$SERVER" "mkdir -p $REMOTE_DIR"

# 2. Sync project (exclude large dirs)
rsync -avz --progress \
    -e "ssh -i $KEY -p $PORT" \
    --exclude '__pycache__' \
    --exclude '.git' \
    --exclude 'drmas_base' \
    --exclude 'outputs' \
    --exclude '*.pyc' \
    --exclude 'refine-logs' \
    ~/auto-research/dual-grpo/ \
    "$SERVER:$REMOTE_DIR/"

echo ""
echo "=== Files synced. Setting up remote environment ==="

# 3. Install dependencies and run a quick test
ssh -i "$KEY" -p "$PORT" "$SERVER" << 'REMOTE_SCRIPT'
cd /data/chenhongrui/dual-grpo
export PYTHONPATH=/data/chenhongrui/dual-grpo:$PYTHONPATH

# Check if peft is installed
/data/anaconda3/envs/med_rec/bin/python -c "import peft; print('peft OK')" 2>/dev/null || \
    /data/anaconda3/envs/med_rec/bin/pip install peft --quiet

# Quick sanity check
/data/anaconda3/envs/med_rec/bin/python -c "
import torch
from src.ssr_module import build_ssr_encoder, SSR_STRATEGIES
print('SSR strategies:', list(SSR_STRATEGIES.keys()))
print('CUDA available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
    print('GPU memory:', torch.cuda.get_device_properties(0).total_mem / 1e9, 'GB')
print('All imports OK')
"

echo ""
echo "=== Server ready! ==="
echo "To run experiments:"
echo "  ssh -i $HOME/.ssh/id_server_chen -p 2222 chenhongrui@122.225.39.134"
echo "  cd /data/chenhongrui/dual-grpo"
echo "  screen -S dual_grpo"
echo "  CUDA_VISIBLE_DEVICES=0 /data/anaconda3/envs/med_rec/bin/python -m src.dual_grpo_trainer --use-ssr --ssr-strategy mlp"
REMOTE_SCRIPT

echo "Done!"
