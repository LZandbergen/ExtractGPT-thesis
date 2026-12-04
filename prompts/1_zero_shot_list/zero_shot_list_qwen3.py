"""
Zero-shot list evaluation for Qwen3, with or without a LoRA adapter.

Same prompt wording, sampling settings, answer parsing and metrics as zero_shot_list.py. Differences:
- Messages use role "user" and plain text. Qwen3's chat template drops messages with role "human".
- Thinking is switched off, so the model answers directly like the Llama runs.
- The model runs in bfloat16 and sampling is seeded.
"""
import json
import random
from datetime import datetime
from json import JSONDecodeError

import click
import torch
from dotenv import load_dotenv
from pydantic import ValidationError
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from pieutils import create_pydanctic_models_from_known_attributes, save_populated_task, parse_llm_response_to_json
from pieutils.evaluation import evaluate_predictions
from pieutils.preprocessing import update_task_dict_from_test_set
from pieutils.timing import GenerationTimer, Stopwatch

CACHE_DIR = "/vol/csedu-nobackup/project/lzandbergen/ExtractGPT/cache"
SYSTEM_MESSAGE = 'You are a world-class algorithm for extracting information in structured formats. '
TASK_PREFIX = "Extract the attribute values from the product {part} in a JSON format. Valid " \
              "attributes are {attributes}. If an attribute is not present in the product title, " \
              "the attribute value is supposed to be 'n/a'."


@click.command()
@click.option('--dataset', required=True, help='Dataset Name')
@click.option('--model', required=True, help='Base model, e.g. Qwen/Qwen3-8B')
@click.option('--adapter', default=None, help='Folder with a LoRA adapter (default: zero-shot base model)')
@click.option('--limit', default=None, type=click.IntRange(min=1), help='Test run on N random examples')
@click.option('--split', default='test', type=click.Choice(['test', 'val']), help='Evaluate on test.jsonl or val.jsonl')
def main(dataset, model, adapter, limit, split):
    with open('prompts/task_template.json', 'r') as f:
        task_dict = json.load(f)
    task_dict['task_name'] = "multiple_attribute_values-great"
    task_dict['task_prefix'] = TASK_PREFIX
    task_dict['dataset_name'] = dataset
    task_dict['timestamp'] = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    task_dict = update_task_dict_from_test_set(task_dict, split=split)
    if split != 'test':
        task_dict['task_name'] += f'_{split}'  # Keep validation results separate from test results

    if limit is not None:
        n = min(limit, len(task_dict['examples']))
        task_dict['examples'] = random.Random(42).sample(task_dict['examples'], n)
        task_dict['task_name'] += f'_test{n}'  # Keep test results separate from full runs

    # The model name is part of the result filename
    task_dict['model'] = '_'.join(adapter.rstrip('/').split('/')[-2:]) if adapter else model
    task_dict['base_model'] = model
    task_dict['adapter'] = adapter

    timer = GenerationTimer()
    with Stopwatch() as load_watch:
        tokenizer = AutoTokenizer.from_pretrained(model, cache_dir=CACHE_DIR)
        llm = AutoModelForCausalLM.from_pretrained(model, cache_dir=CACHE_DIR, torch_dtype=torch.bfloat16,
                                                   device_map={"": 0})
        if adapter:
            from peft import PeftModel
            llm = PeftModel.from_pretrained(llm, adapter)  # Not merged, so the timing includes the LoRA layers
        llm.eval()
    timer.model_load_seconds = load_watch.seconds
    print(f"Model: {task_dict['model']}, adapter: {adapter}")

    pydantic_models = create_pydanctic_models_from_known_attributes(task_dict['known_attributes'])
    eos_token_ids = [tokenizer.convert_tokens_to_ids(token) for token in ("<|im_end|>", "<|endoftext|>")]
    truncated = 0

    def select_and_run_llm(category, input_text, part='title'):
        nonlocal truncated
        pred = None
        if len(input_text) == 0:
            return pred
        attributes = ', '.join(task_dict['known_attributes'][category])
        messages = [{"role": "system", "content": SYSTEM_MESSAGE},
                    {"role": "user", "content": TASK_PREFIX.format(part=part, attributes=attributes)},
                    {"role": "user", "content": input_text}]
        inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                                               return_tensors='pt', return_dict=True).to(llm.device)
        with torch.inference_mode(), Stopwatch() as watch:
            # top_k=50 is the default used by the Llama runs, Qwen3's own default is 20
            output = llm.generate(**inputs, max_new_tokens=256, do_sample=True, temperature=0.1, top_p=0.9, top_k=50,
                                  eos_token_id=eos_token_ids, pad_token_id=eos_token_ids[1])
        answer_ids = output[0][inputs['input_ids'].shape[1]:]
        timer.record(watch.seconds, inputs['input_ids'].shape[1], len(answer_ids))
        if answer_ids[-1].item() not in eos_token_ids:
            truncated += 1
        response = tokenizer.decode(answer_ids, skip_special_tokens=True)
        print(response)

        try:
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                response = response.split("```")[1].split("```")[0].strip()
            pred = pydantic_models[category](**json.loads(response))
            print(json.loads(response))
        except ValidationError as valError:
            print(valError)
        except JSONDecodeError:
            converted_response = parse_llm_response_to_json(response)
            try:
                pred = pydantic_models[category](**converted_response)
            except Exception as e:
                print(e)
        except Exception as e:
            print(e)
            print('Response: ')
            print(response)
        return pred

    preds = [select_and_run_llm(example['category'], example['input']) for example in tqdm(task_dict['examples'])]

    task_dict['total_tokens'] = 0
    print(f"Predictions missing: {sum(pred is None for pred in preds)}, answers cut off at 256 tokens: {truncated}")
    task_dict['results'] = evaluate_predictions(preds, task_dict)
    timer.store(task_dict, dtype='bfloat16')
    save_populated_task(task_dict['task_name'], task_dict)


if __name__ == '__main__':
    load_dotenv()
    random.seed(42)
    set_seed(42)
    main()
