"""
Inference timing shared by the evaluation scripts.

Only the generation call is timed: from the moment the prompt is ready until the generated tokens are back.
Model loading is timed separately; parsing and scoring are not timed. The GPU is synchronised before both
clock readings, so queued GPU work is not missed. The first WARMUP examples include CUDA start-up costs and
are left out of the summary (their times are still stored).

Times are only comparable between runs on the same GPU type; the hardware is stored with the summary.
"""
import os
import platform
import statistics
import time

WARMUP = 3


def _synchronize():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def hardware_info():
    import torch
    import transformers
    info = {
        'node': platform.node(),
        'slurm_job_id': os.getenv('SLURM_JOB_ID'),
        'torch': torch.__version__,
        'transformers': transformers.__version__,
        'cuda': torch.version.cuda,
    }
    if torch.cuda.is_available():
        info['gpu'] = torch.cuda.get_device_name(0)
        info['gpu_count'] = torch.cuda.device_count()
    return info


class Stopwatch:
    """Time one block of GPU work: `with Stopwatch() as watch: ...`, then read watch.seconds."""

    def __enter__(self):
        _synchronize()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        _synchronize()
        self.seconds = time.perf_counter() - self.start
        return False


class GenerationTimer:
    def __init__(self, warmup=WARMUP):
        self.warmup = warmup
        self.records = []  # One per generation call: seconds, input tokens, generated tokens
        self.model_load_seconds = None

    def record(self, seconds, input_tokens, output_tokens):
        self.records.append({'seconds': seconds, 'input_tokens': input_tokens, 'output_tokens': output_tokens})

    def summary(self, dtype=None):
        measured = self.records[self.warmup:]
        result = {
            'warmup_examples_excluded': min(self.warmup, len(self.records)),
            'measured_examples': len(measured),
            'model_load_seconds': self.model_load_seconds,
            'dtype': dtype,
            'batch_size': 1,
            'hardware': hardware_info(),
        }
        if measured:
            seconds = [r['seconds'] for r in measured]
            total_seconds = sum(seconds)
            total_output = sum(r['output_tokens'] for r in measured)
            result.update({
                'seconds_per_example_mean': statistics.mean(seconds),
                'seconds_per_example_median': statistics.median(seconds),
                'seconds_per_example_p95': sorted(seconds)[max(0, int(round(0.95 * len(seconds))) - 1)],
                'total_generation_seconds': total_seconds,
                'input_tokens_mean': statistics.mean(r['input_tokens'] for r in measured),
                'output_tokens_mean': statistics.mean(r['output_tokens'] for r in measured),
                'output_tokens_per_second': total_output / total_seconds if total_seconds > 0 else None,
            })
        return result

    def store(self, task_dict, dtype=None):
        task_dict['timing'] = self.summary(dtype)
        task_dict['timing_per_example'] = self.records
        timing = task_dict['timing']
        if timing['measured_examples']:
            print(f"Timing on {timing['hardware'].get('gpu')}: median {timing['seconds_per_example_median']:.3f} s "
                  f"per example, {timing['output_tokens_per_second']:.1f} generated tokens/s, "
                  f"model load {timing['model_load_seconds']:.1f} s")
