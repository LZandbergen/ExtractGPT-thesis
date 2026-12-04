"""
Split each dataset's train.jsonl into train_split.jsonl and val.jsonl (10%, stratified by category, seed 42).

The fine-tuning file written by finetuning/1_zero_shot_list/ft_list.py has exactly one record per line of
train.jsonl, in the same order. The same indices are used to split it, so the fine-tuning data and the
validation records with gold labels always come from the same split.

train.jsonl and test.jsonl are not changed. Run from the ExtractGPT folder:
    python preprocessing/make_validation_split.py
"""
import json
import os
import random
from collections import defaultdict

PROCESSED = 'data/processed_datasets'
FINETUNING = 'data/processed_datasets_gpt3_5_ft'
DATASETS = ['oa-mine', 'ae-110k']
VAL_FRACTION = 0.1
SEED = 42


def read_lines(path):
    with open(path) as f:
        return [line for line in f.read().split('\n') if line.strip()]


def write_lines(path, lines):
    if os.path.exists(path):
        raise FileExistsError(f'{path} already exists; delete it first to make a new split')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    for dataset in DATASETS:
        train_lines = read_lines(f'{PROCESSED}/{dataset}/train.jsonl')
        ft_lines = read_lines(f'{FINETUNING}/{dataset}/ft_multiple_attribute_values-{dataset}.jsonl')
        train = [json.loads(line) for line in train_lines]
        ft = [json.loads(line) for line in ft_lines]

        # The fine-tuning record at index i must be built from train record i
        assert len(train) == len(ft), f'{dataset}: {len(train)} train records but {len(ft)} fine-tuning records'
        for i, (record, ft_record) in enumerate(zip(train, ft)):
            assert ft_record['messages'][-2]['content'] == record['input'], f'{dataset}: record {i} is not aligned'

        by_category = defaultdict(list)
        for i, record in enumerate(train):
            by_category[record['category']].append(i)

        rng = random.Random(SEED)
        val_indices = set()
        for category in sorted(by_category):
            indices = by_category[category]
            n_val = max(1, round(len(indices) * VAL_FRACTION))
            val_indices.update(rng.sample(indices, n_val))

        # Keep the original order within both parts
        train_idx = [i for i in range(len(train)) if i not in val_indices]
        val_idx = sorted(val_indices)

        write_lines(f'{PROCESSED}/{dataset}/train_split.jsonl', [train_lines[i] for i in train_idx])
        write_lines(f'{PROCESSED}/{dataset}/val.jsonl', [train_lines[i] for i in val_idx])
        ft_prefix = f'{FINETUNING}/{dataset}/ft_multiple_attribute_values-{dataset}'
        write_lines(f'{ft_prefix}-train_split.jsonl', [ft_lines[i] for i in train_idx])
        write_lines(f'{ft_prefix}-val.jsonl', [ft_lines[i] for i in val_idx])
        write_lines(f'{PROCESSED}/{dataset}/val_indices.json', [json.dumps(val_idx)])

        print(f'{dataset}: {len(train_idx)} train, {len(val_idx)} validation')
        for category in sorted(by_category):
            n_val = sum(1 for i in by_category[category] if i in val_indices)
            print(f'    {category}: {len(by_category[category]) - n_val} train, {n_val} validation')


if __name__ == '__main__':
    main()
