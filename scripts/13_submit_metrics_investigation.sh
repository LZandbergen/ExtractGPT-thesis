#!/bin/bash
# Metrics investigation (MI): Llama 3 8B on the test set of one dataset with per-example logging of the product
# text, expected values, model output, parsed prediction and the VC/VW/VN/NV/NN class of every attribute.
# Four runs: zero-shot; fine-tuned on the test dataset (best epoch on its val); fine-tuned on the other dataset,
# once with its best epoch on its own val and once with its best epoch on the test dataset's val
# (epochs from results/val_protocol/selection.csv).
# Run on the login node from the ExtractGPT folder:
#   bash scripts/13_submit_metrics_investigation.sh [oa-mine|ae-110k]    # default oa-mine
# Logs: logs/<dataset>/mi_*.log; Slurm output: ../logs/mi-*.out. EVAL_ARGS (e.g. "--limit 3") for a smoke test.
# The runs are named <task>_mi, so collect_test_results.py does not pick them up.
set -e
PROJECT=/vol/csedu-nobackup/project/lzandbergen
# Any GPU that fits the model (cn104's 11 GB cards do not). Some GPUs are used by processes outside Slurm, so a
# job on a busy GPU submits itself again later (GPU_RETRIES times, every RETRY_MINUTES); see check_gpu in
# 12_val_protocol.sh. Timings can therefore come from other GPU types than the test runs.
GRES=${GRES:-gpu:1}
export EXCLUDE=${EXCLUDE:-cn104} GPU_RETRIES=${GPU_RETRIES:-24} RETRY_MINUTES=${RETRY_MINUTES:-30}
# 4 h is the das-small maximum; a normal run takes ~75 min, so this allows a 3x slowdown on a shared GPU
export JOB_TIME=${JOB_TIME:-4:00:00}
export LOG_PREFIX=mi EPOCHS=5 RUN_SUFFIX=${RUN_SUFFIX:-}
cd $PROJECT/ExtractGPT
args="--log_metrics True $EVAL_ARGS"
test=${1:-oa-mine}
case $test in
    oa-mine) other=ae-110k; t=oa; o=ae; own_epoch=3; other_own_epoch=5; other_test_epoch=4 ;;
    ae-110k) other=oa-mine; t=ae; o=oa; own_epoch=5; other_own_epoch=3; other_test_epoch=2 ;;
    *) echo "Unknown dataset: $test" >&2; exit 1 ;;
esac
submit() {
    local name=$1; shift
    sbatch --parsable --gres="$GRES" --exclude="$EXCLUDE" --time="$JOB_TIME" --job-name="$name" \
        --output="$PROJECT/logs/mi-%x-%j.out" --error="$PROJECT/logs/mi-%x-%j.err" scripts/12_val_protocol.sh "$@"
}
echo "Test dataset: $test"
# 1. Zero-shot base model
echo "zero-shot:                         $(submit mi-$t-zs-llama3-8b zeroshot llama3-8b $test $args)"
# 2. Fine-tuned on the test dataset, best epoch on its val
echo "$test ft, best $test val (e$own_epoch):  $(submit mi-$t-$t-e$own_epoch-llama3-8b eval llama3-8b $test epoch$own_epoch test $test -- $args)"
# 3. Fine-tuned on the other dataset, best epoch on its own val
echo "$other ft, best $other val (e$other_own_epoch):  $(submit mi-$t-$o-e$other_own_epoch-llama3-8b eval llama3-8b $other epoch$other_own_epoch test $test -- $args)"
# 4. Fine-tuned on the other dataset, best epoch on the test dataset's val
echo "$other ft, best $test val (e$other_test_epoch):  $(submit mi-$t-$o-e$other_test_epoch-llama3-8b eval llama3-8b $other epoch$other_test_epoch test $test -- $args)"
