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
#SBATCH --time=2:00:00
#SBATCH --signal=USR2@300
#SBATCH --output=/vol/csedu-nobackup/project/lzandbergen/logs/vp-%x-%j.out
#SBATCH --error=/vol/csedu-nobackup/project/lzandbergen/logs/vp-%x-%j.err

# Validation protocol: fine-tune on train_split, choose the epoch on val, report on test.
# Normally submitted by scripts/12_submit_val_protocol.sh.
#
# Usage: sbatch scripts/12_val_protocol.sh train <model> <dataset> [fine-tuning_jsonl.py arguments]
#        sbatch scripts/12_val_protocol.sh eval  <model> <train_dataset> <epochN|final> <val|test> <eval_dataset>... [-- eval arguments]
#        sbatch scripts/12_val_protocol.sh zeroshot <model> <dataset> [eval arguments]
#   model: llama3-8b, qwen3-1.7b, qwen3-4b or qwen3-8b
#   train  fine-tunes EPOCHS (default 5) epochs on train_split and logs the validation loss after each epoch
#   eval   evaluates the checkpoint of epoch N (or the final adapter) on the given split of each eval dataset
#   zeroshot evaluates the base model without an adapter on the test set of the dataset
# RUN_SUFFIX (environment variable) is appended to the run name, e.g. -smoke.
# LOG_PREFIX (environment variable, default vp) starts the eval log names, e.g. mi for the metrics investigation.
set -e
PROJECT=/vol/csedu-nobackup/project/lzandbergen
FT_DATA=$PROJECT/ExtractGPT/data/processed_datasets_gpt3_5_ft
mode=${1:?Missing mode, see usage}
model=${2:?Missing model, see usage}
dataset=${3:?Missing dataset, see usage}
shift 3
EPOCHS=${EPOCHS:-5}
LOG_PREFIX=${LOG_PREFIX:-vp}

case $model in
    llama3-8b) base=meta-llama/Meta-Llama-3-8B-Instruct ;;
    qwen3-*)   size=${model#qwen3-}; base=Qwen/Qwen3-${size^^} ;;
    *) echo "Unknown model: $model" >&2; exit 1 ;;
esac
run=${model}-${dataset}-list-${EPOCHS}epochs-val${RUN_SUFFIX}
run_dir=$PROJECT/lars-zandbergen-pdf-extraction-main/models/fine-tuned/$run
echo "Node: $(hostname), mode: $mode, model: $base, run: $run"

# The model needs ~16 GB on the GPU. A GPU that Slurm assigns can already be used by a process outside Slurm
# (seen on cn105 and cn117 on 2026-12-14); then the model is offloaded to the CPU and the run fails later.
check_gpu() {
    local free
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    echo "GPU: $(nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader | head -1), free ${free} MiB"
    [ "${free:-0}" -ge "${MIN_FREE_MIB:-18000}" ] || { echo "Not enough free GPU memory on the assigned GPU, stopping" >&2; exit 3; }
}

case $mode in
    train)
        cd "$PROJECT/lars-zandbergen-pdf-extraction-main"
        if [ "$model" = llama3-8b ]; then
            source "$PROJECT/.venv/bin/activate"
            precision=fp16  # As in the earlier Llama runs
        else
            source "$PROJECT/.venv-qwen3/bin/activate"
            export HF_HUB_OFFLINE=1
            precision=bf16
        fi
        srun python -u fine-tuning_jsonl.py --base_model "$base" --run_name "$run" --precision $precision \
            --epochs "$EPOCHS" \
            --data_path "$FT_DATA/$dataset/ft_multiple_attribute_values-$dataset-train_split.jsonl" \
            --eval_data_path "$FT_DATA/$dataset/ft_multiple_attribute_values-$dataset-val.jsonl" "$@"
        ;;
    eval)
        which=${1:?Missing epochN or final}
        split=${2:?Missing split}
        shift 2
        eval_datasets=()
        while [ $# -gt 0 ] && [ "$1" != -- ]; do eval_datasets+=("$1"); shift; done
        [ "${1:-}" != -- ] || shift
        [ ${#eval_datasets[@]} -gt 0 ] || { echo "Missing eval dataset" >&2; exit 1; }

        if [ "$which" = final ]; then
            adapter=$run_dir
        else
            epoch=${which#epoch}
            # Checkpoints are saved once per epoch, so the N-th checkpoint by step is epoch N
            mapfile -t checkpoints < <(ls -d "$run_dir"/checkpoint-* | sort -t- -k2 -n)
            [ ${#checkpoints[@]} -eq "$EPOCHS" ] || { echo "Expected $EPOCHS checkpoints in $run_dir, found ${#checkpoints[@]}" >&2; exit 1; }
            adapter=${checkpoints[$((epoch - 1))]}
        fi
        [ -f "$adapter/adapter_config.json" ] || { echo "No adapter found in $adapter" >&2; exit 1; }
        echo "Adapter: $adapter"

        check_gpu
        cd "$PROJECT/ExtractGPT"
        if [ "$model" = llama3-8b ]; then
            source "$PROJECT/ExtractGPT/.Extract_venv/bin/activate"
        else
            source "$PROJECT/.venv-qwen3/bin/activate"
            export PYTHONPATH=$PROJECT/ExtractGPT HF_HUB_OFFLINE=1
        fi
        for eval_dataset in "${eval_datasets[@]}"; do
            mkdir -p "logs/$eval_dataset"
            log="logs/$eval_dataset/${LOG_PREFIX}_${split}_${eval_dataset}_$(basename "$run_dir")_$(basename "$adapter")_${SLURM_JOB_ID}.log"
            echo "Evaluating on $split of $eval_dataset, log: $log"
            if [ "$model" = llama3-8b ]; then
                srun python -u prompts/1_zero_shot_list/zero_shot_list.py --dataset "$eval_dataset" --model "$adapter" \
                    --verbose True --split "$split" "$@" > "$log"
            else
                srun python -u prompts/1_zero_shot_list/zero_shot_list_qwen3.py --dataset "$eval_dataset" --model "$base" \
                    --adapter "$adapter" --split "$split" "$@" > "$log"
            fi
        done
        ;;
    zeroshot)
        check_gpu
        cd "$PROJECT/ExtractGPT"
        mkdir -p "logs/$dataset"
        log="logs/$dataset/${LOG_PREFIX}_zeroshot_test_${dataset}_${model}_${SLURM_JOB_ID}.log"
        echo "Zero-shot on test of $dataset, log: $log"
        if [ "$model" = llama3-8b ]; then
            source "$PROJECT/ExtractGPT/.Extract_venv/bin/activate"
            srun python -u prompts/1_zero_shot_list/zero_shot_list.py --dataset "$dataset" --model "$base" \
                --verbose True "$@" > "$log"
        else
            source "$PROJECT/.venv-qwen3/bin/activate"
            export PYTHONPATH=$PROJECT/ExtractGPT HF_HUB_OFFLINE=1
            srun python -u prompts/1_zero_shot_list/zero_shot_list_qwen3.py --dataset "$dataset" --model "$base" \
                "$@" > "$log"
        fi
        ;;
    *) echo "Unknown mode: $mode" >&2; exit 1 ;;
esac
