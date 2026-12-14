#!/bin/bash
# Metrics investigation (MI): Llama 3 8B on the OA-mine test set with per-example logging of the product text,
# expected values, model output, parsed prediction and the VC/VW/VN/NV/NN class of every attribute.
# Run on the login node from the ExtractGPT folder:
#   bash scripts/13_submit_metrics_investigation.sh
# Logs: logs/oa-mine/mi_*.log; Slurm output: ../logs/mi-*.out. EVAL_ARGS (e.g. "--limit 3") for a smoke test.
# The runs are named <task>_mi, so collect_test_results.py does not pick them up.
set -e
PROJECT=/vol/csedu-nobackup/project/lzandbergen
# Any GPU: on 2026-12-14 the RTX 3090 that Slurm assigned on cn105 was already 22 GB full (a process outside
# Slurm), so the model was offloaded to the CPU and failed. Timings are therefore not comparable with the test runs.
GRES=${GRES:-gpu:1}
EXCLUDE=${EXCLUDE:-cn104,cn105}
export LOG_PREFIX=mi EPOCHS=5 RUN_SUFFIX=${RUN_SUFFIX:-}
cd $PROJECT/ExtractGPT
args="--log_metrics True $EVAL_ARGS"
submit() {
    local name=$1; shift
    sbatch --parsable --gres="$GRES" --exclude="$EXCLUDE" --job-name="$name" \
        --output="$PROJECT/logs/mi-%x-%j.out" --error="$PROJECT/logs/mi-%x-%j.err" scripts/12_val_protocol.sh "$@"
}
# 1. Zero-shot base model
echo "zero-shot:                       $(submit mi-zs-llama3-8b zeroshot llama3-8b oa-mine $args)"
# 2. Fine-tuned on OA-mine, best epoch on OA-mine val (epoch 3, checkpoint-3918)
echo "oa-mine ft, best oa-mine val:    $(submit mi-oa-e3-llama3-8b eval llama3-8b oa-mine epoch3 test oa-mine -- $args)"
# 3. Fine-tuned on AE-110k, best epoch on AE-110k val (epoch 5, checkpoint-7055)
echo "ae-110k ft, best ae-110k val:    $(submit mi-ae-e5-llama3-8b eval llama3-8b ae-110k epoch5 test oa-mine -- $args)"
# 4. Fine-tuned on AE-110k, best epoch on OA-mine val (epoch 4, checkpoint-5644)
echo "ae-110k ft, best oa-mine val:    $(submit mi-ae-e4-llama3-8b eval llama3-8b ae-110k epoch4 test oa-mine -- $args)"
