#!/bin/bash
# Pull results from Jarvis Labs instance
# Usage: ./deploy/sync_from_jarvis.sh

rsync -avz \
  jarvis:/home/rd4ad_multi/results/ \
  ~/Desktop/repos/rd4ad-multiclass/results/

echo "Results synced from Jarvis."
