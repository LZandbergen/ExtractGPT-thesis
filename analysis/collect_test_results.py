"""
Collect the test results of the checkpoints chosen by select_epochs_val.py into one CSV.

Reads results/val_protocol<suffix>/selection.csv, finds the test result of every RQ1 and RQ2 choice in
prompts/runs (the latest one if a run was repeated) and writes results/val_protocol<suffix>/test_results.csv
with scores, timing and hardware. Exits with an error if a result is missing, after writing the rows it found.
Run from the ExtractGPT folder; select_epochs_val.py --submit queues it after the test runs.
With --zeroshot it collects the zero-shot test results of the base models into zeroshot_results.csv instead
(queued by scripts/12_submit_zeroshot.sh).
"""
import argparse
import csv
import glob
import gzip
import json
import os
import sys

MODELS_DIR = '/vol/csedu-nobackup/project/lzandbergen/lars-zandbergen-pdf-extraction-main/models/fine-tuned'
TEST_TASK = 'multiple_attribute_values-great'
COLUMNS = ['rq', 'model', 'train_dataset', 'test_dataset', 'epoch', 'checkpoint', 'val_micro_f1',
           'test_micro_f1', 'test_micro_precision', 'test_micro_recall', 'test_macro_f1', 'test_examples',
           'seconds_per_example_median', 'seconds_per_example_p95', 'seconds_per_example_mean',
           'output_tokens_per_second', 'output_tokens_mean', 'input_tokens_mean', 'model_load_seconds',
           'dtype', 'gpu', 'node', 'slurm_job_id', 'timestamp', 'result_file']


BASE_MODELS = {'llama3-8b': 'meta-llama/Meta-Llama-3-8B-Instruct', 'qwen3-1.7b': 'Qwen/Qwen3-1.7B',
               'qwen3-4b': 'Qwen/Qwen3-4B', 'qwen3-8b': 'Qwen/Qwen3-8B'}
DATASETS = ['oa-mine', 'ae-110k']
ZEROSHOT_COLUMNS = ['model', 'test_dataset'] + COLUMNS[COLUMNS.index('test_micro_f1'):]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run_suffix', default=os.getenv('RUN_SUFFIX', ''))
    parser.add_argument('--allow_limit', action='store_true', help='Accept --limit test runs (smoke tests only)')
    parser.add_argument('--zeroshot', action='store_true',
                        help='Collect the zero-shot test results of the base models into zeroshot_results.csv instead')
    parser.add_argument('--models', nargs='+', default=list(BASE_MODELS), help='Models for --zeroshot')
    return parser.parse_args()


def is_test_task(task_name, allow_limit):
    if task_name == TEST_TASK:
        return True
    # A --limit run on the test split is named <TEST_TASK>_test<N>; one on validation <TEST_TASK>_val_test<N>
    suffix = task_name[len(TEST_TASK):] if task_name.startswith(TEST_TASK) else ''
    return allow_limit and suffix.startswith('_test') and suffix[len('_test'):].isdigit()


def load_test_results(allow_limit):
    """Return {(run, checkpoint, dataset): (timestamp, path, task)}, the latest result per key."""
    results = {}
    for path in glob.glob('prompts/runs/task_run_chat*.gz'):
        if '-val' not in path:
            continue  # Not a validation-protocol model (only to skip reading other files)
        with gzip.open(path, 'rt') as f:
            task = json.load(f)
        if not is_test_task(task['task_name'], allow_limit) or 'results' not in task:
            continue
        adapter = (task.get('adapter') or task['model']).rstrip('/')
        run, checkpoint = adapter.split('/')[-2:]
        key = (run, checkpoint, task['dataset_name'])
        if key not in results or task['timestamp'] > results[key][0]:
            results[key] = (task['timestamp'], path, task)
    return results


def score_columns(timestamp, path, task):
    """The scores, timing and hardware of one result file."""
    timing = task.get('timing', {})
    hardware = timing.get('hardware', {})
    micro, macro = task['results']['micro'], task['results']['macro']
    return {
        'test_micro_f1': micro['micro_f1'], 'test_micro_precision': micro['micro_precision'],
        'test_micro_recall': micro['micro_recall'], 'test_macro_f1': macro['macro_f1'],
        'test_examples': len(task['examples']),
        **{key: timing.get(key) for key in ['seconds_per_example_median', 'seconds_per_example_p95',
                                            'seconds_per_example_mean', 'output_tokens_per_second',
                                            'output_tokens_mean', 'input_tokens_mean', 'model_load_seconds', 'dtype']},
        'gpu': hardware.get('gpu'), 'node': hardware.get('node'), 'slurm_job_id': hardware.get('slurm_job_id'),
        'timestamp': timestamp, 'result_file': os.path.basename(path),
    }


def write_csv(path, columns, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} results to {path}')


def collect_zeroshot(args, out_dir):
    """Latest timed zero-shot test result (no adapter) of every base model on every dataset."""
    found = {}
    for path in glob.glob('prompts/runs/task_run_chat*.gz'):
        name = os.path.basename(path)
        model = next((m for m, base in BASE_MODELS.items() if base.replace('/', '_') in name), None)
        if model is None:
            continue
        with gzip.open(path, 'rt') as f:
            task = json.load(f)
        # Only runs of the current code (with timing) of the base model itself
        if (task.get('adapter') is not None or task['model'] != BASE_MODELS[model] or 'timing' not in task
                or 'results' not in task or not is_test_task(task['task_name'], args.allow_limit)):
            continue
        key = (model, task['dataset_name'])
        if key not in found or task['timestamp'] > found[key][0]:
            found[key] = (task['timestamp'], path, task)

    rows, missing = [], []
    for model in args.models:
        for dataset in DATASETS:
            if (model, dataset) not in found:
                missing.append(f'{model} on test of {dataset}')
                continue
            rows.append({'model': model, 'test_dataset': dataset, **score_columns(*found[(model, dataset)])})
    write_csv(f'{out_dir}/zeroshot_results.csv', ZEROSHOT_COLUMNS, rows)
    for r in rows:
        print(f"  {r['model']:<11} zero-shot on {r['test_dataset']:<8}: micro F1 {r['test_micro_f1']:6.2f}, "
              f"median {r['seconds_per_example_median']:.2f} s/example on {r['gpu']}")
    return missing


def main():
    args = parse_args()
    out_dir = f'results/val_protocol{args.run_suffix}'
    os.makedirs(out_dir, exist_ok=True)
    if args.zeroshot:
        missing = collect_zeroshot(args, out_dir)
        if missing:
            print('Missing zero-shot results:', *missing, sep='\n  ', file=sys.stderr)
            sys.exit(1)
        return
    with open(f'{out_dir}/selection.csv') as f:
        selections = list(csv.DictReader(f))
    results = load_test_results(args.allow_limit)

    rows, missing = [], []
    for s in selections:
        checkpoints = sorted(glob.glob(f"{MODELS_DIR}/{s['run']}/checkpoint-*"), key=lambda p: int(p.split('-')[-1]))
        for rq, test_dataset in [('rq1', s['train_dataset']), ('rq2', s['rq2_eval_dataset'])]:
            epoch = int(s[f'{rq}_epoch'])
            checkpoint = os.path.basename(checkpoints[epoch - 1])
            found = results.get((s['run'], checkpoint, test_dataset))
            if found is None:
                missing.append(f"{rq}: {s['run']} {checkpoint} on test of {test_dataset}")
                continue
            rows.append({
                'rq': rq, 'model': s['model'], 'train_dataset': s['train_dataset'], 'test_dataset': test_dataset,
                'epoch': epoch, 'checkpoint': checkpoint, 'val_micro_f1': s[f'{rq}_val_micro_f1'],
                **score_columns(*found),
            })

    write_csv(f'{out_dir}/test_results.csv', COLUMNS, rows)
    for r in rows:
        print(f"  {r['rq']} {r['model']:<11} {r['train_dataset']:>8} -> {r['test_dataset']:<8} epoch {r['epoch']}: "
              f"test micro F1 {r['test_micro_f1']:6.2f} (val {float(r['val_micro_f1']):6.2f})")
    if missing:
        print('Missing test results:', *missing, sep='\n  ', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
