#!/bin/bash
# Zero-shot test runs of the base models (no adapter) on one GPU type, so their inference times are
# comparable with the fine-tuned test runs. Run on the login node from the ExtractGPT folder:
#   bash scripts/12_submit_zeroshot.sh            # starts at 17:30
#   BEGIN=now bash scripts/12_submit_zeroshot.sh
# When all runs have ended, results/val_protocol<suffix>/zeroshot_results.csv is written.
# MODELS, DATASETS, GRES, RUN_SUFFIX and EVAL_ARGS (e.g. "--limit 8") can be set for smoke tests.
set -e
BEGIN=${BEGIN:-17:30}
MODELS=${MODELS:-"llama3-8b qwen3-1.7b qwen3-4b qwen3-8b"}
DATASETS=${DATASETS:-"oa-mine ae-110k"}
GRES=${GRES:-gpu:rtx_3090:1}
export RUN_SUFFIX=${RUN_SUFFIX:-}
cd /vol/csedu-nobackup/project/lzandbergen/ExtractGPT

jobs=()
for model in $MODELS; do
    for dataset in $DATASETS; do
        job=$(sbatch --parsable --begin="$BEGIN" --gres="$GRES" --job-name="zs-$model-$dataset$RUN_SUFFIX" \
            scripts/12_val_protocol.sh zeroshot "$model" "$dataset" $EVAL_ARGS)
        echo "zero-shot $model $dataset: $job"
        jobs+=("$job")
    done
done

# afterany: also runs when a zero-shot job failed, and then reports what is missing
limit_arg=$([ -n "$EVAL_ARGS" ] && echo --allow_limit || true)
collect=$(sbatch --parsable --dependency=afterany:$(IFS=:; echo "${jobs[*]}") --job-name="collect-zs$RUN_SUFFIX" \
    scripts/12_collect_test_results.sh --zeroshot --run_suffix="$RUN_SUFFIX" --models $MODELS $limit_arg)
echo "collect: $collect"
