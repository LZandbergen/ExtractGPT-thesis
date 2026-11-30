#!/bin/bash
#SBATCH --account=das
#SBATCH --partition=das-prio,das
#SBATCH --exclude=cn104
#SBATCH --qos=das-small
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --output=/vol/csedu-nobackup/project/lzandbergen/logs/cuda-check-venv-%j.out
#SBATCH --error=/vol/csedu-nobackup/project/lzandbergen/logs/cuda-check-venv-%j.err

set -euo pipefail

source /vol/csedu-nobackup/project/lzandbergen/.venv/bin/activate
cd /vol/csedu-nobackup/project/lzandbergen/ExtractGPT

echo "Python: $(command -v python)"
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())'
python scripts/check_cluster_cuda.py
