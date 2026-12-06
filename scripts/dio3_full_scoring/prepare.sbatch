#!/usr/bin/env bash
#SBATCH --job-name=dio3-esm2-prepare
#SBATCH --account=kempner_bsabatini_lab
#SBATCH --partition=kempner_priority
#SBATCH --qos=kemp_cpu_id59
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
set -euo pipefail
REPO=/n/holylfs06/LABS/bsabatini_lab/Everyone/tbush/binder_design/bindocracy
ROOT=${1:?campaign root required}
shift
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
exec "$REPO/.venv/bin/python" "$REPO/scripts/dio3_full_scoring/prepare.py" --root "$ROOT" "$@"
