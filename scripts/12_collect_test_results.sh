#!/bin/bash
#SBATCH --account=das
#SBATCH --partition=das-prio,das
#SBATCH --mail-type=FAIL,END
#SBATCH --mail-user=lars.zandbergen@ru.nl
#SBATCH --qos=das-small
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --exclude=cn104
#SBATCH --time=0:10:00
#SBATCH --output=/vol/csedu-nobackup/project/lzandbergen/logs/vp-%x-%j.out
#SBATCH --error=/vol/csedu-nobackup/project/lzandbergen/logs/vp-%x-%j.err

# Collects the test results of the chosen epochs into results/val_protocol<suffix>/test_results.csv. No GPU needed.
# Usage: sbatch scripts/12_collect_test_results.sh [collect_test_results.py arguments]
set -e
PROJECT=/vol/csedu-nobackup/project/lzandbergen
cd "$PROJECT/ExtractGPT"
source "$PROJECT/.venv-qwen3/bin/activate"
python -u analysis/collect_test_results.py "$@"
