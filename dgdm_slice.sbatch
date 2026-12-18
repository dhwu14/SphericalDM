#!/bin/bash
#SBATCH --job-name=SphericalDM
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=24:00:00
#SBATCH --output=logs/spherical_slice_%A_%a.out
#SBATCH --error=logs/spherical_slice_%A_%a.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PYTHON=${DGDM_PYTHON:-$(command -v python)}
OUT=${1:?scan directory required}
"$PYTHON" -u profile_slice.py worker --out "$OUT" --task "${SLURM_ARRAY_TASK_ID:?submit with --array}"
