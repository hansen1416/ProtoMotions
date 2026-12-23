#!/bin/bash
#SBATCH --job-name=pm-smoke
#SBATCH --partition=brighton
#SBATCH --gres=gpu:RTX:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
# Submit from the ProtoMotions repo root on Lustre:  sbatch scripts/artemis/smoke_test.slurm
module load proxy/public 2>/dev/null || true   # Isaac Sim may fetch a few online assets
echo "node $(hostname), job $SLURM_JOB_ID, GPUs $CUDA_VISIBLE_DEVICES"
bash scripts/artemis/smoke_test.sh
