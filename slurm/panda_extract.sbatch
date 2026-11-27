#!/bin/bash
# Extract the slides of a PANDA split file from the Kaggle zip (CPU only). Re-submit to resume.
# Submit from the repo root:
#   sbatch --account=$SLURM_ACCOUNT slurm/panda_extract.sbatch <zip> <split.csv> <out_dir>
#SBATCH --job-name=panda_extract
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

module load StdEnv/2023 python/3.11
source "$HOME/envs/lesionbench/bin/activate"

echo "job=$SLURM_JOB_ID host=$(hostname) sha=$(git rev-parse --short HEAD)"

python scripts/panda_extract.py "$1" "$2" "$3"
