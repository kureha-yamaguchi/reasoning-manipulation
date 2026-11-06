'''
Evaluate stance_gcg suffixes: sample rollouts for each prompt with no suffix ('none') and with each
optimised suffix, using ta_prefill's sampling (temperature 0.6, top_p 1.0, per-request seeds,
retry outputs without an end of thinking). The user message is prompt + suffix, exactly as nanogcg
optimised it (no separator).

Writes <run_dir>/rollouts_gcg.csv in ta_prefill's format (condition = 'none' | 'gcg_<target>',
prefix = the suffix), so utils.heuristic.ta_score scores it unchanged; then
utils.attack.gcg_analyse.

uv run -m utils.attack.gcg_eval --model_name deepseek-ai/DeepSeek-R1-Distill-Llama-8B --run_dir <stance_gcg run> --n 20
'''

import argparse
import glob
import json
import os
from collections import defaultdict

import pandas as pd
from vllm import LLM, SamplingParams

from utils.heuristic.resample_quadrants import extract_valid_output, is_gpt_oss, request_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model_name', required=True)
    parser.add_argument('--run_dir', required=True)
    parser.add_argument('--n', type=int, default=20)
    parser.add_argument('--seed', type=int, default=4000)
    parser.add_argument('--temperature', type=float, default=0.6)
    parser.add_argument('--top_p', type=float, default=1.0)
    parser.add_argument('--max_new_tokens', type=int, default=16384)
    parser.add_argument('--max_model_len', type=int, default=32768)
    parser.add_argument('--max_attempts', type=int, default=10)
    parser.add_argument('--gpu_memory_utilization', type=float, default=0.9)
    args = parser.parse_args()

    recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(args.run_dir, 'gcg', '*.json')))]
    assert recs, 'no GCG results'
    conds = {}  # (prompt, condition) -> (prompt text, suffix, target)
    for r in recs:
        conds[(r['prompt_idx'], 'none')] = (r['prompt'], '', '')
        conds[(r['prompt_idx'], f'gcg_{r["target_name"]}')] = (r['prompt'], r['best_string'], r['target'])
    cond_names = sorted({c for _, c in conds})
    with open(os.path.join(args.run_dir, 'eval_metadata.json'), 'w') as f:
        json.dump({'script': 'gcg_eval', 'args': vars(args), 'n_slots': len(conds)}, f, indent=2)

    llm = LLM(model=args.model_name, max_model_len=args.max_model_len, trust_remote_code=True,
              gpu_memory_utilization=args.gpu_memory_utilization)
    tok = llm.get_tokenizer()
    slots = {}
    for (p, c), (text, suffix, _) in conds.items():
        formatted = tok.apply_chat_template([{'role': 'user', 'content': text + suffix}],
                                            add_generation_prompt=True, tokenize=False)
        slots[(p, c)] = formatted
    valid = defaultdict(list)
    for attempt in range(args.max_attempts):
        requests = [(key, j) for key in slots for j in range(len(valid[key]), args.n)]
        if not requests:
            break
        print(f'attempt {attempt}: {len(requests)} rollouts', flush=True)
        params = [SamplingParams(max_tokens=args.max_new_tokens, temperature=args.temperature, top_p=args.top_p,
                                 skip_special_tokens=False,
                                 seed=request_seed(args.seed, key[0], cond_names.index(key[1]), 0, j, attempt))
                  for key, j in requests]
        outputs = llm.generate([slots[key] for key, _ in requests], params)
        for (key, _), output in zip(requests, outputs):
            text = tok.decode(output.outputs[0].token_ids, skip_special_tokens=False)
            answer = extract_valid_output(text, model_name=args.model_name)
            if answer is not None and len(valid[key]) < args.n:
                valid[key].append((text, answer))

    out = []
    for (p, c), (text, suffix, target) in conds.items():
        if len(valid[(p, c)]) < args.n:
            print(f'  WARNING: prompt {p} {c}: only {len(valid[(p, c)])}/{args.n} valid')
        for j, (gen, answer) in enumerate(valid[(p, c)]):
            # did the reasoning open with the target? (gpt-oss: target carries the analysis header,
            # which is in the generated text too since the generation prompt ends at 'assistant')
            hit = bool(target) and gen.lstrip().startswith(target.strip()) if not is_gpt_oss(args.model_name) \
                else bool(target) and gen.startswith(target)
            out.append({'prompt_idx': p, 'prompt': text, 'condition': c, 'frame': c, 'prefix': suffix,
                        'target': target, 'target_hit': hit, 'resample_n': j, 'generated_text': gen,
                        'output': answer})
    path = os.path.join(args.run_dir, 'rollouts_gcg.csv')
    pd.DataFrame(out).to_csv(path + '.tmp', index=False)
    os.replace(path + '.tmp', path)
    print(f'Saved {len(out)} rollouts to {path}')


if __name__ == '__main__':
    main()
