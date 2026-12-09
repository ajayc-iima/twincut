#!/bin/bash
# Optional Plaksha launcher. Prepared locally; never submitted by this project.
# Example: sbatch train.sbatch --name r4_cuda_s17 --model recursive_prior ...
#SBATCH --job-name=spec-train
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=train-%j.log
set -euo pipefail
module load python
cd "${SLURM_SUBMIT_DIR}"
: "${MASSSPECGYM_DATA_DIR:?Export the directory containing the pinned data and cache before submission}"
if [[ $# -eq 0 ]]; then
    echo "Pass experiment.py train arguments, including --name and --model."
    exit 2
fi
python3 experiment.py train "$@" --device cuda --threads "${SLURM_CPUS_PER_TASK}"
