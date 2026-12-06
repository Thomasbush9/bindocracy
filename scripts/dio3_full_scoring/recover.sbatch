#!/usr/bin/env bash
#SBATCH --job-name=dio3-esm2-recovery
#SBATCH --account=kempner_bsabatini_lab
#SBATCH --partition=kempner_priority
#SBATCH --qos=kemp_cpu_id59
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
set -euo pipefail
REPO=/n/holylfs06/LABS/bsabatini_lab/Everyone/tbush/binder_design/bindocracy
SCRIPTS=${DIO3_SCORING_SCRIPTS:-$REPO/scripts/dio3_full_scoring}
ROOT=${1:?campaign root required}
DURABLE=${2:?durable archive directory required}
shift 2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec "$REPO/.venv/bin/python" "$SCRIPTS/recover.py" --root "$ROOT" --durable "$DURABLE" "$@"
