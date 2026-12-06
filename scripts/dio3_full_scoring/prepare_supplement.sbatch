#!/usr/bin/env bash
#SBATCH --job-name=dio3-esm2-add-prepare
#SBATCH --account=kempner_bsabatini_lab
#SBATCH --partition=kempner_h100_priority
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -euo pipefail
REPO=/n/holylfs06/LABS/bsabatini_lab/Everyone/tbush/binder_design/bindocracy
SCRIPTS=${DIO3_SCORING_SCRIPTS:-$REPO/scripts/dio3_full_scoring}
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
exec "$REPO/.venv/bin/python" "$SCRIPTS/prepare_supplement.py" "$@"
