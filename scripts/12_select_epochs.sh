#!/bin/bash
#SBATCH --account=das
#SBATCH --partition=das-prio,das
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=lars.zandbergen@ru.nl
#SBATCH --qos=das-small
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --exclude=cn104
#SBATCH --time=0:15:00
#SBATCH --output=/vol/csedu-nobackup/project/lzandbergen/logs/vp-%x-%j.out
#SBATCH --error=/vol/csedu-nobackup/project/lzandbergen/logs/vp-%x-%j.err

# Chooses the epochs on validation micro F1 and submits the test runs. No GPU needed.
# Usage: sbatch scripts/12_select_epochs.sh [select_epochs_val.py arguments]
set -e
PROJECT=/vol/csedu-nobackup/project/lzandbergen
cd "$PROJECT/ExtractGPT"
source "$PROJECT/.venv-qwen3/bin/activate"
python -u analysis/select_epochs_val.py --submit "$@"
