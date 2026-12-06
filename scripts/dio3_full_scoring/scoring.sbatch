#!/usr/bin/env bash
#SBATCH --job-name=dio3-esmfold2-full
#SBATCH --account=kempner_bsabatini_lab
#SBATCH --partition=kempner_h100_priority
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --no-requeue
set -euo pipefail
ROOT=${1:?Usage: scoring.sbatch ROOT [worker arguments]}
shift
WORKSPACE=/n/holylfs06/LABS/bsabatini_lab/Everyone/tbush/binder_design
PREVIOUS=/n/netscratch/kempner_bsabatini_lab/Lab/tbush/chai1-confhard2-20261103/scoring/esmfold2
SCRIPTS=${DIO3_SCORING_SCRIPTS:-$WORKSPACE/bindocracy/scripts/dio3_full_scoring}
export MOSAIC_SIF="$WORKSPACE/images/mosaic.sif"
export MOSAIC_WEIGHTS="$WORKSPACE/mosaic_setup/weights"
export MOSAIC_DEV_SRC="$PREVIOUS/runtime_complete"
unset SINGULARITY_BINDPATH APPTAINER_BINDPATH
export MOSAIC_SCRATCH="$ROOT/scratch/${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}_${SLURM_RESTART_COUNT:-0}"
mkdir -p "$MOSAIC_SCRATCH"/{home/tmp,jax_cache,out}
export SINGULARITYENV_HF_HUB_OFFLINE=1
export SINGULARITYENV_TRANSFORMERS_OFFLINE=1
export SINGULARITYENV_HF_DATASETS_OFFLINE=1
export SINGULARITYENV_TMPDIR="$MOSAIC_SCRATCH/home/tmp"
export SINGULARITYENV_XDG_CACHE_HOME="$MOSAIC_SCRATCH/home/.cache"
export SINGULARITYENV_JAX_COMPILATION_CACHE_DIR=/jax_cache
export SINGULARITYENV_TORCHINDUCTOR_CACHE_DIR="$MOSAIC_SCRATCH/home/torchinductor"
export SINGULARITYENV_TRITON_CACHE_DIR="$MOSAIC_SCRATCH/home/triton"
export SINGULARITYENV_CUDA_CACHE_PATH="$MOSAIC_SCRATCH/home/cuda"
exec bash "$ROOT/runtime/mosaic-exec.sh" python "$SCRIPTS/worker.py" --root "$ROOT" --hours 5.5 "$@"
