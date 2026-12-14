import json
import random
from datetime import datetime
from json import JSONDecodeError

import click
import torch
import transformers
from dotenv import load_dotenv
from langchain import LLMChain, HuggingFacePipeline
from langchain.callbacks import get_openai_callback
from langchain.chat_models import ChatOpenAI
from langchain.prompts import HumanMessagePromptTemplate, ChatPromptTemplate
from langchain.schema import SystemMessage
from pydantic import ValidationError
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

from pieutils import create_pydanctic_models_from_known_attributes, save_populated_task, parse_llm_response_to_json
from pieutils.evaluation import evaluate_predictions, classify_example_attributes, calculate_micro_scores, \
    NN, NV, VN, VC, VW
from pieutils.fusion import fuse_models
from pieutils.preprocessing import update_task_dict_from_test_set
from pieutils.timing import GenerationTimer, Stopwatch


@click.command()
@click.option('--dataset', default='oa-mine', help='Dataset Name')
@click.option('--model', default='gpt-3.5-turbo-0613', help='Model name')
@click.option('--verbose', default=True, help='Verbose mode')
@click.option('--limit', default=None, type=click.IntRange(min=1), help='Test run on N random examples')
@click.option('--split', default='test', type=click.Choice(['test', 'val']), help='Evaluate on test.jsonl or val.jsonl')
@click.option('--log_metrics', default=False, type=bool,
              help='Metrics investigation: log text, targets, response and VC/VW/VN/NV/NN per example')
def main(dataset, model, verbose, limit, split, log_metrics):
    # Load task template
    with open('prompts/task_template.json', 'r') as f:
        task_dict = json.load(f)

    task_dict['task_name'] = "multiple_attribute_values-great"
    task_dict['task_prefix'] = "Extract the attribute values from the product {part} in a JSON format. Valid " \
                               "attributes are {attributes}. If an attribute is not present in the product title, " \
                               "the attribute value is supposed to be 'n/a'."

    # task_dict['data_source'] = dataset
    task_dict['dataset_name'] = dataset
    task_dict['timestamp'] = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    # Load examples into task dict
    task_dict = update_task_dict_from_test_set(task_dict, split=split)
    if split != 'test':
        task_dict['task_name'] += f'_{split}'  # Keep validation results separate from test results

    # Optional test run on a fixed random subset. Without --limit the full test set is used.
    if limit is not None:
        n = min(limit, len(task_dict['examples']))
        task_dict['examples'] = random.Random(42).sample(task_dict['examples'], n)
        task_dict['task_name'] += f'_test{n}'  # Keep test results separate from full runs
    if log_metrics:
        if dataset in ('mave', 'mave_v2'):
            raise click.UsageError('--log_metrics is not supported for mave')
        task_dict['task_name'] += '_mi'  # Keep metrics-investigation runs out of the collected test results

    # Initialize model
    task_dict['model'] = model
    timer = GenerationTimer()  # Only filled for the 'llama' branch
    load_watch = Stopwatch().__enter__()
    if 'gpt-3' in task_dict['model'] or 'gpt-4' in task_dict['model']:
        llm = ChatOpenAI(model_name=task_dict['model'], temperature=0)
    else:
        if 'StableBeluga' in task_dict['model']:
            tokenizer = AutoTokenizer.from_pretrained(task_dict['model'], use_fast=False,
                                                      cache_dir="/vol/csedu-nobackup/project/lzandbergen/ExtractGPT/cache")
            model = AutoModelForCausalLM.from_pretrained(task_dict['model'], torch_dtype=torch.float16,
                                                         low_cpu_mem_usage=True, device_map="auto")
            model.tie_weights()

            pipe = pipeline(
                "text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256, temperature=0, top_p=0.95)
            llm = HuggingFacePipeline(pipeline=pipe)
        elif 'SOLAR' in task_dict['model']:
            tokenizer = AutoTokenizer.from_pretrained(task_dict['model'], cache_dir="/vol/csedu-nobackup/project/lzandbergen/ExtractGPT/cache")
            model = AutoModelForCausalLM.from_pretrained(
                task_dict['model'],
                device_map="auto",
                torch_dtype=torch.float16,
                load_in_8bit=True,
                rope_scaling={"type": "dynamic", "factor": 2}  # allows handling of longer inputs
            )
            model.tie_weights()
            pipe = pipeline(
                "text-generation", model=model, tokenizer=tokenizer, max_new_tokens=256, temperature=0, use_cache=True)
            llm = HuggingFacePipeline(pipeline=pipe)
        elif 'llama' in task_dict['model']:

            tokenizer = AutoTokenizer.from_pretrained(task_dict['model'], cache_dir="/vol/csedu-nobackup/project/lzandbergen/ExtractGPT/cache")
            model = AutoModelForCausalLM.from_pretrained(
                task_dict['model'],
                cache_dir="/vol/csedu-nobackup/project/lzandbergen/ExtractGPT/cache",
                torch_dtype=torch.float16,
                device_map="auto",
            )
            model.tie_weights()

            hf_pipeline = transformers.pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                device_map="auto"
            )

            terminators = [
                hf_pipeline.tokenizer.eos_token_id,
                hf_pipeline.tokenizer.convert_tokens_to_ids("<|eot_id|>")
            ]

            llm = HuggingFacePipeline(pipeline=hf_pipeline)

        else:
            print('Unknown model!')
    load_watch.__exit__(None, None, None)
    timer.model_load_seconds = load_watch.seconds

    # Save populated task and make sure that it is saved in the correct folder!
    save_populated_task(task_dict['task_name'], task_dict)

    pydantic_models = create_pydanctic_models_from_known_attributes(task_dict['known_attributes'])
    # Create chains to extract attribute values from product titles
    system_setting = SystemMessage(
        content='You are a world-class algorithm for extracting information in structured formats. ')
    human_task_prompt = HumanMessagePromptTemplate.from_template(task_dict['task_prefix'])
    human_message_prompt = HumanMessagePromptTemplate.from_template("{input}")
    prompt = ChatPromptTemplate(messages=[system_setting, human_task_prompt, human_message_prompt])

    chain = LLMChain(
        prompt=prompt,
        llm=llm,
        verbose=verbose
    )

    last_response = {'text': None}  # Raw response of the last call, for --log_metrics

    def select_and_run_llm(category, input_text, part='title'):
        pred = None
        last_response['text'] = None
        if len(input_text) == 0:
            # No input text provided.
            return pred
        if 'llama' in task_dict['model']:
            messages = [{"role": "system", "content": prompt.messages[0].content},
                        {"role": "human", "content": prompt.messages[1].format(part=part, attributes=', '.join(task_dict['known_attributes'][category]))},
                        {"role": "human", "content": prompt.messages[2].format(input=input_text)}]

            hf_prompt = hf_pipeline.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            # The timing includes the pipeline's own tokenization and decoding of this one prompt
            with Stopwatch() as watch:
                hf_outputs = hf_pipeline(hf_prompt, max_new_tokens=256,
                                      eos_token_id=terminators,
                                      do_sample=True,
                                      temperature=0.1,
                                      top_p=0.9
                                      )
            response = hf_outputs[0]["generated_text"][len(hf_prompt):]
            # Token counts are taken afterwards by re-tokenizing; the end-of-turn token is not counted
            timer.record(watch.seconds,
                         len(hf_pipeline.tokenizer(hf_prompt, add_special_tokens=False)['input_ids']),
                         len(hf_pipeline.tokenizer(response, add_special_tokens=False)['input_ids']))
            if not log_metrics:
                print(response)

        else:
            response = chain.run(input=input_text, attributes=', '.join(task_dict['known_attributes'][category]), part=part)
        last_response['text'] = response

        try:
            if "```json" in response:
                response = response.split("```json")[1].split("```")[0].strip()
            elif "```" in response:
                response = response.split("```")[1].split("```")[0].strip()

            # Convert json string into pydantic model
            pred = pydantic_models[category](**json.loads(response))
            if verbose and not log_metrics:
                json_response = json.loads(response)
                print(json_response)
        except ValidationError as valError:
            print(valError)
        except JSONDecodeError as e:
            converted_response = parse_llm_response_to_json(response)
            try:
                pred = pydantic_models[category](**converted_response)
            except ValidationError as valError:
                print(valError)
            except Exception as e:
                print(e)
        except Exception as e:
            print(e)
            print('Response: ')
            print(response)
        return pred

    metric_rows = []  # Per example: the attribute rows of classify_example_attributes
    metric_totals = {VC: 0, VW: 0, VN: 0, NV: 0, NN: 0}

    def format_counts(counts):
        return '  '.join(f'{c.upper()}={counts[c]}' for c in (VC, VW, VN, NV, NN))

    def log_example_metrics(i, example, response, pred):
        # pred.json() is exactly the string that evaluate_predictions scores
        pred_json = pred.json() if pred is not None else ''
        rows = classify_example_attributes(example['target_scores'], pred_json,
                                           task_dict['known_attributes'][example['category']])
        counts = {c: 0 for c in metric_totals}
        for row in rows:
            if row['class'] is not None:
                counts[row['class']] += 1
                metric_totals[row['class']] += 1

        def show(value, empty):
            return empty if value is None else (' | '.join(value) if isinstance(value, list) else str(value))

        print('=' * 100)
        print(f"MI example {i + 1}/{len(task_dict['examples'])}  category: {example['category']}")
        print(f"Product text : {example['input']}")
        print(f"Expected     : {json.dumps({a: list(v) for a, v in example['target_scores'].items()}, ensure_ascii=False)}")
        print('Model output :')
        print('    ' + (response.strip().replace('\n', '\n    ') if response else '<no response>'))
        print(f"Parsed       : {pred_json if pred_json else '<not parsed: every scored attribute counts as no prediction>'}")
        width = max(len(r['attribute']) for r in rows) + 2
        print(f"    {'Attribute':<{width}}{'Class':<10}{'Expected':<40}Predicted")
        for row in rows:
            label = row['class'].upper() if row['class'] is not None else 'unscored'
            print(f"    {row['attribute']:<{width}}{label:<10}{show(row['target'], '(not in target)'):<40}"
                  f"{show(row['prediction'], 'n/a')}")
        print(f"MI counts    : {format_counts(counts)}")
        print(f"MI running   : {format_counts(metric_totals)}")
        return rows

    with get_openai_callback() as cb:
        # Mave dataset has multiple sources. We need to iterate over all of them.
        if dataset == 'mave':
            part_predictions = {}
            parts = ['title', 'description', 'features', 'attributes']
            # Run LLM for each part of the product
            for part in parts:
                example_part = part if part != 'title' else 'input'
                example_part = example_part if example_part != 'attributes' else 'rest'
                preds = [select_and_run_llm(example['category'], example[example_part], part=part) for example in
                         tqdm(task_dict['examples'], disable=not verbose)]
                part_predictions[example_part] = preds

            # Combine all predictions using a majority vote
            preds = [fuse_models(pydantic_models[example['category']], pred_title, pred_description, pred_features,
                                 pred_rest)
                     for example, pred_title, pred_description, pred_features, pred_rest
                     in zip(task_dict['examples'], part_predictions['input'], part_predictions['description'],
                            part_predictions['features'], part_predictions['rest'])]
        elif dataset == 'mave_v2':
            hashed_predictions = {category: {} for category in
                                  task_dict['known_attributes']}  # Cache predictions per category
            preds = []
            # Run LLM for each part of the product
            for example in tqdm(task_dict['examples'], disable=not verbose):
                example_preds = []
                hashed_input = hash(example['input'])
                if hashed_input in hashed_predictions[example['category']]:
                    example_preds.append(hashed_predictions[example['category']][hashed_input])
                    print("Cached")
                    continue
                title_prediction = select_and_run_llm(example['category'], example['input'], part='title')
                hashed_predictions[example['category']][hashed_input] = title_prediction
                example_preds.append(title_prediction)

                for description in example['paragraphs']:
                    hashed_description = hash(description)
                    if hashed_description in hashed_predictions[example['category']]:
                        example_preds.append(hashed_predictions[example['category']][hashed_description])
                        print("Cached")
                        continue

                    description_prediction = select_and_run_llm(example['category'], description, part='description')
                    hashed_predictions[example['category']][hashed_description] = description_prediction
                    example_preds.append(description_prediction)

                pred = fuse_models(pydantic_models[example['category']], *example_preds)
                if verbose:
                    print(pred)
                preds.append(pred)
        elif log_metrics:
            preds = []
            for i, example in enumerate(tqdm(task_dict['examples'], disable=not verbose)):
                pred = select_and_run_llm(example['category'], example['input'])
                preds.append(pred)
                metric_rows.append(log_example_metrics(i, example, last_response['text'], pred))
        else:
            preds = [select_and_run_llm(example['category'], example['input']) for example in
                     tqdm(task_dict['examples'], disable=not verbose)]

        task_dict['total_tokens'] = cb.total_tokens
        print(f"Total Tokens: {cb.total_tokens}")

    # Calculate recall, precision and f1
    task_dict['results'] = evaluate_predictions(preds, task_dict)
    if log_metrics:
        # evaluate_predictions rebuilt the examples, so the classes are added afterwards
        for example, rows in zip(task_dict['examples'], metric_rows):
            example['metric_classes'] = rows
        task_dict['metric_class_totals'] = dict(metric_totals)
        precision, recall, f1 = calculate_micro_scores(metric_totals)
        official = task_dict['results']['micro']
        print('=' * 100)
        print(f"MI totals    : {format_counts(metric_totals)}")
        print('MI micro     : precision = VC / (VC + VW + NV), recall = VC / (VC + VW + VN)')
        print(f"MI micro     : precision {precision}, recall {recall}, f1 {f1}")
        same = (precision, recall, f1) == (official['micro_precision'], official['micro_recall'], official['micro_f1'])
        print(f"MI check     : {'matches' if same else 'DIFFERS FROM'} the official scores {official}")
        # NN is not part of any score; the official count leaves out attribute-category pairs with only NN
    if timer.records:
        timer.store(task_dict, dtype='float16')
    # Save populated task and make sure that it is saved in the correct folder!
    save_populated_task(task_dict['task_name'], task_dict)


if __name__ == '__main__':
    load_dotenv()
    random.seed(42)
    main()
