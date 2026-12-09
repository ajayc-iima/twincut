#!/bin/bash
# This tests the prototype on an allocated GPU; it does NOT train MassSpecGym.
# Submit from this directory. No account/QOS is guessed for the user's account.
#SBATCH --job-name=spec-smoke
#SBATCH --partition=rtx
#SBATCH --gres=gpu:1g.24gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=smoke-%j.log
set -euo pipefail
module load python
cd "${SLURM_SUBMIT_DIR}"
python3 test_model.py --device cuda
