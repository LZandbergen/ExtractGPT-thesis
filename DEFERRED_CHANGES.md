# Deferred changes

Known issues left unfixed while reproducing the paper's results. Do not apply these during the reproduction phase: they change prompts, generation or parsing, so they can change scores.

"Main script" is `prompts/2_zero_shot_schema/zero_shot_schema_description_with_example_values.py`; "second script" is `zero_shot_schema_description.py` in the same folder. Line numbers refer to the main script at commit 330495a.

Evidence: "tested" means observed in Slurm job 12621555 (2026-11-30, Meta-Llama-3-8B-Instruct); "read" means found by reading the code.

| # | Issue | Where | Proposed change | Evidence |
|---|---|---|---|---|
| 1 | Message objects are passed as text, so the prompt contains `content="..." additional_kwargs={}` | Main script 242-245; second script has the same code | Append `.content` to each `.format(...)` | tested |
| 2 | Role `human` is used; Llama 3 expects `user` | Main script 244-245; second script has the same code | Use `"role": "user"` | tested |
| 3 | LLMChain prompts are flat `System: ... Human: ...` text without the chat template; the model keeps generating after the JSON | Schema generation in both scripts; verification and error handling in the main script | Use `apply_chat_template` and the terminators | tested |
| 4 | No `max_new_tokens` on the LangChain pipeline; the model's total limit of 4096 tokens applies | Main script 99-104; second script has the same code | Set it, e.g. 1024, with `eos_token_id=terminators` | tested |
| 5 | Schema replies go straight to `json.loads`, so code fences or extra text fail | Main script 153; second script has the same call | Extract the JSON block first | tested on sample replies |
| 6 | The fallback for missing examples indexes a list with a dict | Main script 164-166 | `for a in response_dict['attributes']: a.setdefault('examples', [])` | read |
| 7 | A broad `except` hides errors and yields empty predictions | Main script 323 | Catch specific exceptions | read |
| 8 | `train_percentage` (0.2) is in the log file name but is not passed, so 1.0 is used | `scripts/09_run_prompts_with_llama_3.sh` | Pass `--train_percentage` or rename the log | read |
| 9 | Schemas written by Llama are still saved under the name `default_gpt3_5` | `save_meta_model` calls in both scripts | Save under the actual model name | read |

Items 1 and 2 were already in the authors' Llama 3 code, so fixing them makes results less comparable with the paper.
