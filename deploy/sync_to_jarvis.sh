#!/bin/bash
# Push code to Jarvis Labs instance
# Usage: ./deploy/sync_to_jarvis.sh

rsync -avz \
  --exclude '.git' \
  --exclude 'results' \
  --exclude '__pycache__' \
  --exclude '*.pt' \
  --exclude '*.pyc' \
  --exclude 'models_legacy' \
  --exclude '.ipynb_checkpoints' \
  ~/Desktop/repos/rd4ad-multiclass/ \
  jarvis:/home/rd4ad_multi/

echo "Synced to Jarvis. Run: ssh jarvis 'cd /home/rd4ad_multi && pip install -e .'"
