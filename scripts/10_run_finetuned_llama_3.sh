#!/bin/bash
#SBATCH --account=das
#SBATCH --partition=das-prio,das
#SBATCH --mail-type=ALL
#SBATCH --mail-user=lars.zandbergen@ru.nl
#SBATCH --qos=das-small
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --exclude=cn104
#SBATCH --time=4:00:00
#SBATCH --output=/vol/csedu-nobackup/project/lzandbergen/logs/myjob-%j.out
#SBATCH --error=/vol/csedu-nobackup/project/lzandbergen/logs/myjob-%j.err

source /vol/csedu-nobackup/project/lzandbergen/ExtractGPT/.Extract_venv/bin/activate

# Check if the script is running on a GPU node
echo "Node: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

# Usage (from the ExtractGPT folder):
#   sbatch scripts/10_run_finetuned_llama_3.sh <dataset> <run_name>/<checkpoint> [zero_shot_list.py arguments]
# Example:
#   sbatch scripts/10_run_finetuned_llama_3.sh oa-mine llama3-8b-oa-mine-list-3epochs/checkpoint-4356 --limit 20
set -e
models=../lars-zandbergen-pdf-extraction-main/models/fine-tuned
dataset=${1:?Missing dataset, see usage}
checkpoint=${2:?Missing checkpoint, see usage}
shift 2

model=${models}/${checkpoint}
if [ ! -f "$model/adapter_config.json" ]; then
    echo "No adapter found in $model" >&2
    exit 1
fi

mkdir -p "logs/${dataset}"
python -u prompts/1_zero_shot_list/zero_shot_list.py --dataset "$dataset" --model "$model" \
    --verbose True "$@" > "logs/${dataset}/zero_shot_list_${dataset}_${checkpoint//\//_}_${SLURM_JOB_ID}.log"
