#!/bin/bash
#SBATCH --account=das
#SBATCH --partition=das-prio,das
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=lars.zandbergen@ru.nl
#SBATCH --qos=das-small
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --exclude=cn104
#SBATCH --time=4:00:00
#SBATCH --signal=USR2@300
#SBATCH --output=/vol/csedu-nobackup/project/lzandbergen/logs/qwen3-%x-%j.out
#SBATCH --error=/vol/csedu-nobackup/project/lzandbergen/logs/qwen3-%x-%j.err

# Usage: sbatch scripts/11_run_qwen3.sh <zeroshot|train|eval|cross> <8B|4B|1.7B> <oa-mine|ae-110k> [extra arguments]
#   zeroshot  evaluate the untuned model on the dataset's test set
#   train     fine-tune 3 epochs on the dataset, saving a checkpoint after each epoch
#   eval      evaluate the final (epoch 3) adapter trained on the dataset
#   cross     evaluate the final adapter trained on the OTHER dataset on this dataset's test set
# RUN_SUFFIX (environment variable) is appended to the fine-tuned model's folder name.
set -e
PROJECT=/vol/csedu-nobackup/project/lzandbergen
mode=${1:?Missing mode, see usage}
size=${2:?Missing size, see usage}
dataset=${3:?Missing dataset, see usage}
shift 3

base=Qwen/Qwen3-${size}
train_dataset=$dataset
if [ "$mode" = cross ]; then
    case $dataset in
        oa-mine) train_dataset=ae-110k ;;
        ae-110k) train_dataset=oa-mine ;;
        *) echo "No cross dataset known for: $dataset" >&2; exit 1 ;;
    esac
fi
run=qwen3-${size,,}-${train_dataset}-list-3epochs${RUN_SUFFIX}
adapter=$PROJECT/lars-zandbergen-pdf-extraction-main/models/fine-tuned/$run

source "$PROJECT/.venv-qwen3/bin/activate"
export PYTHONPATH=$PROJECT/ExtractGPT
export HF_HUB_OFFLINE=1  # Models are already in ExtractGPT/cache
echo "Node: $(hostname), mode: $mode, model: $base, dataset: $dataset"

case $mode in
    train)
        cd "$PROJECT/lars-zandbergen-pdf-extraction-main"
        srun python -u fine-tuning_jsonl.py --base_model "$base" --run_name "$run" --precision bf16 --epochs 3 \
            --data_path "$PROJECT/ExtractGPT/data/processed_datasets_gpt3_5_ft/$dataset/ft_multiple_attribute_values-$dataset.jsonl" "$@"
        ;;
    zeroshot|eval|cross)
        cd "$PROJECT/ExtractGPT"
        adapter_args=()
        if [ "$mode" != zeroshot ]; then
            [ -f "$adapter/adapter_config.json" ] || { echo "No adapter found in $adapter" >&2; exit 1; }
            adapter_args=(--adapter "$adapter")
        fi
        log_mode=$mode
        [ "$mode" != cross ] || log_mode=cross_${train_dataset}_to
        mkdir -p "logs/$dataset"
        srun python -u prompts/1_zero_shot_list/zero_shot_list_qwen3.py --dataset "$dataset" --model "$base" \
            "${adapter_args[@]}" "$@" > "logs/$dataset/${log_mode}_${dataset}_qwen3-${size,,}${RUN_SUFFIX}_${SLURM_JOB_ID}.log"
        ;;
    *) echo "Unknown mode: $mode" >&2; exit 1 ;;
esac
