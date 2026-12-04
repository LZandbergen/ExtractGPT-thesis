"""
Choose the epoch of every validation-protocol run on validation micro F1 and (optionally) submit the test runs.

RQ1 (in-domain):      the epoch with the best micro F1 on the validation set of the training dataset,
                      tested on the test set of the training dataset.
RQ2 (generalization): the epoch with the best micro F1 on the validation set of the other dataset,
                      tested on the test set of the other dataset.
Ties go to the earliest epoch. Run from the ExtractGPT folder, normally via scripts/12_select_epochs.sh.
"""
import argparse
import csv
import glob
import gzip
import json
import os
import shlex
import subprocess
import sys

DATASETS = ['oa-mine', 'ae-110k']
OTHER = {'oa-mine': 'ae-110k', 'ae-110k': 'oa-mine'}
MODELS_DIR = '/vol/csedu-nobackup/project/lzandbergen/lars-zandbergen-pdf-extraction-main/models/fine-tuned'
VAL_TASK = 'multiple_attribute_values-great_val'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', default=['llama3-8b', 'qwen3-1.7b', 'qwen3-4b', 'qwen3-8b'])
    parser.add_argument('--epochs', type=int, default=int(os.getenv('EPOCHS', 5)))
    parser.add_argument('--run_suffix', default=os.getenv('RUN_SUFFIX', ''))
    parser.add_argument('--allow_limit', action='store_true', help='Also accept --limit runs (smoke tests only)')
    parser.add_argument('--submit', action='store_true', help='Submit the test runs of the chosen epochs')
    parser.add_argument('--test_gres', default='gpu:rtx_3090:1',
                        help='GPU for the test runs; one GPU type keeps their inference times comparable')
    parser.add_argument('--eval_args', default='', help='Extra eval arguments for the test runs, e.g. "--limit 5"')
    return parser.parse_args()


def load_val_scores(allow_limit):
    """Return {(run, checkpoint, eval_dataset): (timestamp, micro_f1, macro_f1)}, the latest result per key."""
    scores = {}
    for path in glob.glob('prompts/runs/task_run_chat*.gz'):
        if '_val_' not in os.path.basename(path):
            continue
        with gzip.open(path, 'rt') as f:
            task = json.load(f)
        name_ok = task['task_name'] == VAL_TASK or (allow_limit and task['task_name'].startswith(VAL_TASK))
        if not name_ok or 'results' not in task:
            continue
        adapter = (task.get('adapter') or task['model']).rstrip('/')
        run, checkpoint = adapter.split('/')[-2:]
        key = (run, checkpoint, task['dataset_name'])
        value = (task['timestamp'], task['results']['micro']['micro_f1'], task['results']['macro']['macro_f1'])
        if key not in scores or value[0] > scores[key][0]:
            scores[key] = value
    return scores


def best_epoch(f1_by_epoch):
    # max() keeps the first maximum, so ties go to the earliest epoch
    return max(range(1, len(f1_by_epoch) + 1), key=lambda epoch: f1_by_epoch[epoch - 1])


def main():
    args = parse_args()
    scores = load_val_scores(args.allow_limit)
    out_dir = f'results/val_protocol{args.run_suffix}'
    os.makedirs(out_dir, exist_ok=True)

    rows, selections, missing = [], [], []
    for model in args.models:
        for train_dataset in DATASETS:
            run = f'{model}-{train_dataset}-list-{args.epochs}epochs-val{args.run_suffix}'
            checkpoints = sorted(glob.glob(f'{MODELS_DIR}/{run}/checkpoint-*'), key=lambda p: int(p.split('-')[-1]))
            if len(checkpoints) != args.epochs:
                missing.append(f'{run}: {len(checkpoints)} checkpoints instead of {args.epochs}')
                continue
            f1 = {}
            for eval_dataset in DATASETS:
                f1[eval_dataset] = []
                for epoch, checkpoint in enumerate(checkpoints, start=1):
                    key = (run, os.path.basename(checkpoint), eval_dataset)
                    if key not in scores:
                        missing.append(f'{run} epoch {epoch} on val of {eval_dataset}')
                        f1[eval_dataset].append(float('-inf'))
                        continue
                    _, micro, macro = scores[key]
                    f1[eval_dataset].append(micro)
                    rows.append([model, train_dataset, eval_dataset, epoch, os.path.basename(checkpoint), micro, macro])
            other = OTHER[train_dataset]
            selections.append({
                'model': model, 'train_dataset': train_dataset, 'run': run,
                'rq1_epoch': best_epoch(f1[train_dataset]), 'rq1_val_micro_f1': max(f1[train_dataset]),
                'rq2_eval_dataset': other,
                'rq2_epoch': best_epoch(f1[other]), 'rq2_val_micro_f1': max(f1[other]),
                # For reference only: the epoch a source-only selection would pick for RQ2 is the RQ1 epoch
            })

    with open(f'{out_dir}/val_scores.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'train_dataset', 'eval_dataset', 'epoch', 'checkpoint', 'val_micro_f1', 'val_macro_f1'])
        writer.writerows(rows)
    with open(f'{out_dir}/selection.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(selections[0]) if selections else ['model'])
        writer.writeheader()
        writer.writerows(selections)

    print(f'Validation micro F1 per epoch (written to {out_dir}):')
    for row in rows:
        print('  {:<11} trained on {:<8} val of {:<8} epoch {} ({}): micro F1 {:6.2f}, macro F1 {:6.2f}'.format(*row))
    print('Selection:')
    for s in selections:
        print(f"  {s['run']}: RQ1 epoch {s['rq1_epoch']} ({s['rq1_val_micro_f1']:.2f}), "
              f"RQ2 epoch {s['rq2_epoch']} on {s['rq2_eval_dataset']} ({s['rq2_val_micro_f1']:.2f})")

    if missing:
        print('Missing results, nothing is submitted:', *missing, sep='\n  ', file=sys.stderr)
        sys.exit(1)

    if args.submit:
        test_jobs = []
        for s in selections:
            for rq, epoch, test_dataset in [('rq1', s['rq1_epoch'], s['train_dataset']),
                                            ('rq2', s['rq2_epoch'], s['rq2_eval_dataset'])]:
                command = ['sbatch', '--parsable', f"--job-name=test-{rq}-{s['model']}-{s['train_dataset']}",
                           f'--gres={args.test_gres}', 'scripts/12_val_protocol.sh', 'eval', s['model'], s['train_dataset'],
                           f'epoch{epoch}', 'test', test_dataset]
                if args.eval_args:
                    command += ['--'] + shlex.split(args.eval_args)
                job_id = subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
                test_jobs.append(job_id)
                print(f'Submitted {job_id}: {" ".join(command[2:])}')

        # afterany: also runs when a test job failed, and then reports what is missing
        command = ['sbatch', '--parsable', f'--dependency=afterany:{":".join(test_jobs)}',
                   f'--job-name=collect{args.run_suffix}', 'scripts/12_collect_test_results.sh',
                   f'--run_suffix={args.run_suffix}'] + (['--allow_limit'] if args.allow_limit else [])
        job_id = subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
        print(f'Submitted {job_id}: collect the test results into {out_dir}/test_results.csv')


if __name__ == '__main__':
    main()
