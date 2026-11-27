#!/bin/bash
# PANDA mask classes + patch labels into the patch files (CPU only). Run after preprocess, before features.
# Re-submit to resume: finished slides are skipped.
# Submit from the repo root:  sbatch --account=$SLURM_ACCOUNT slurm/panda_mask_labels.sbatch configs/server_panda.yaml
#SBATCH --job-name=panda_mask_labels
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --array=0-15
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail

CONFIG=${1:-configs/server_panda.yaml}

module load StdEnv/2023 python/3.11 openslide/4.0.0
source "$HOME/envs/lesionbench/bin/activate"

echo "job=$SLURM_JOB_ID array=$SLURM_ARRAY_TASK_ID host=$(hostname) sha=$(git rev-parse --short HEAD)"

python scripts/panda_mask_labels.py --config "$CONFIG" --task-id "$SLURM_ARRAY_TASK_ID" --n-tasks "$SLURM_ARRAY_TASK_COUNT"
