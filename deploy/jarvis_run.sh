#!/bin/bash
# Run training on Jarvis Labs instance
# Usage: ssh jarvis 'bash /home/rd4ad_multi/deploy/jarvis_run.sh configs/mce_multi_class.yaml'

set -e

export PATH="/home/ubuntu/miniconda3/condabin:/home/ubuntu/miniconda3/bin:$PATH"
eval "$(/home/ubuntu/miniconda3/bin/conda shell.bash hook)"
conda activate rd4ad_env

cd /home/rd4ad_multi
pip install -e . 2>/dev/null

CONFIG=${1:-"configs/mce_multi_class.yaml"}

echo "=== Training with config: $CONFIG ==="
python scripts/train.py --config $CONFIG

echo "=== Evaluating ==="
# Get experiment name from config to find the right checkpoint
EXP_NAME=$(python -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(c.get('experiment',{}).get('name','default'))")
CKPT="results/${EXP_NAME}/${EXP_NAME}_final.pt"

if [ -f "$CKPT" ]; then
    python scripts/evaluate.py --config $CONFIG --checkpoint $CKPT

    # Only run latent viz for latent bottleneck models
    BTYPE=$(python -c "import yaml; c=yaml.safe_load(open('$CONFIG')); print(c.get('model',{}).get('bottleneck_type','latent'))")
    if [ "$BTYPE" = "latent" ]; then
        python scripts/visualize_latent.py --config $CONFIG --checkpoint $CKPT
    fi
else
    echo "Checkpoint not found at $CKPT, skipping eval."
fi

echo "=== Done ==="
