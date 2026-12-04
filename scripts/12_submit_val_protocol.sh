#!/bin/bash
# Submits the whole validation protocol. Run on the login node from the ExtractGPT folder:
#   bash scripts/12_submit_val_protocol.sh            # starts at 17:30
#   BEGIN=now bash scripts/12_submit_val_protocol.sh
# 1. train:  every model on both datasets, EPOCHS epochs on train_split (validation loss logged per epoch)
# 2. val:    every epoch's checkpoint on the val sets of both datasets (one job per checkpoint)
# 3. select: once all val jobs have ended, choose the epochs and submit the test runs (RQ1 and RQ2)
# MODELS, DATASETS, EPOCHS, RUN_SUFFIX and extra arguments (EVAL_ARGS, TRAIN_ARGS) can be set for smoke tests.
set -e
BEGIN=${BEGIN:-17:30}
MODELS=${MODELS:-"llama3-8b qwen3-1.7b qwen3-4b qwen3-8b"}
DATASETS=${DATASETS:-"oa-mine ae-110k"}
export EPOCHS=${EPOCHS:-5} RUN_SUFFIX=${RUN_SUFFIX:-}
cd /vol/csedu-nobackup/project/lzandbergen/ExtractGPT

val_jobs=()
for model in $MODELS; do
    for dataset in $DATASETS; do
        train=$(sbatch --parsable --begin="$BEGIN" --job-name="tr-$model-$dataset$RUN_SUFFIX" \
            scripts/12_val_protocol.sh train "$model" "$dataset" $TRAIN_ARGS)
        echo "train $model $dataset: $train"
        for epoch in $(seq 1 "$EPOCHS"); do
            val=$(sbatch --parsable --dependency=afterok:$train --time=1:30:00 \
                --job-name="val-$model-$dataset-e$epoch$RUN_SUFFIX" \
                scripts/12_val_protocol.sh eval "$model" "$dataset" "epoch$epoch" val oa-mine ae-110k -- $EVAL_ARGS)
            val_jobs+=("$val")
        done
        echo "    val jobs: ${val_jobs[*]: -$EPOCHS}"
    done
done

# afterany: the selection also runs when a val job failed, and then reports what is missing instead of submitting
select=$(sbatch --parsable --dependency=afterany:$(IFS=:; echo "${val_jobs[*]}") --job-name="select$RUN_SUFFIX" \
    scripts/12_select_epochs.sh --models $MODELS $SELECT_ARGS)
echo "select: $select"
