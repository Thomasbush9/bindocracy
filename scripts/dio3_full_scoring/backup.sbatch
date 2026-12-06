#!/usr/bin/env bash
#SBATCH --job-name=dio3-full-durable-backup
#SBATCH --account=kempner_bsabatini_lab
#SBATCH --partition=kempner_h100_priority
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --output=/n/netscratch/kempner_bsabatini_lab/Lab/tbush/dio3-esmfold2-full-20261115/logs/backup-%j.log
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
REPO=/n/holylfs06/LABS/bsabatini_lab/Everyone/tbush/binder_design/bindocracy
SOURCE=/n/holylfs06/LABS/bsabatini_lab/Everyone/tbush/binder_design/dio3-generators-20261105-archive/database-5faf73da8e217334608db116276701dc5e6334d145eb9e897ee0717be1010639
exec "$REPO/.venv/bin/python" "${BACKUP_SCRIPT:-$REPO/scripts/dio3_full_scoring/backup.py}" \
  --source "$SOURCE.duckdb" --source-receipt "$SOURCE.json" \
  --optimization /n/netscratch/kempner_bsabatini_lab/Lab/tbush/dio3-confhard2-20261109 \
  --destination /n/holylfs06/LABS/bsabatini_lab/Everyone/tbush/binder_design/dio3-esmfold2-full-20261115-archive \
  --control /n/netscratch/kempner_bsabatini_lab/Lab/tbush/dio3-esmfold2-full-20261115/control \
  --cpus "${SLURM_CPUS_PER_TASK:-4}"
