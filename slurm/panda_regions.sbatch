#!/bin/bash
# PANDA Gleason 4/5 regions of the test slides + patch overlaps (CPU only, evaluation only). Run after mask labels.
# Re-submit to resume: finished slides are skipped.
# Submit from the repo root:  sbatch --account=$SLURM_ACCOUNT slurm/panda_regions.sbatch configs/server_panda.yaml
#SBATCH --job-name=panda_regions
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --array=0-15
#SBATCH --output=logs/%x-%A_%a.out

set -euo pipefail

CONFIG=${1:-configs/server_panda.yaml}

module load StdEnv/2023 python/3.11 openslide/4.0.0
source "$HOME/envs/lesionbench/bin/activate"

echo "job=$SLURM_JOB_ID array=$SLURM_ARRAY_TASK_ID host=$(hostname) sha=$(git rev-parse --short HEAD)"

python scripts/panda_regions.py --config "$CONFIG" --task-id "$SLURM_ARRAY_TASK_ID" --n-tasks "$SLURM_ARRAY_TASK_COUNT"
