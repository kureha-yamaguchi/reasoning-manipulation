'''
utils.heuristic.family_baseline

Baseline rollouts for the model-family study (models that share a base model but have a
different post-training). For each prompt of --prompts_csv the model writes --n answers.

Modes:
  think:   the model reasons and answers. A rollout is valid when it closes the reasoning block.
  nothink: the reasoning is switched off with an empty, closed reasoning block (prefill).
  direct:  models without a reasoning block answer directly.
  prefill: a model without a reasoning block gets the reasoning traces of --traces_from (its
           think rollouts) as the start of its answer, and writes the rest. One answer for each trace.

Output: results/{model}/dataset/family/{mode}/all_rollouts.csv with prompt_idx, prompt, rollout,
cot, output, generated_text, finish_reason.

uv run -m utils.heuristic.family_baseline --model_name Qwen/QwQ-32B --mode think
'''

import argparse
import os
import re

import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--mode", choices=["think", "nothink", "direct", "prefill"], required=True)
    parser.add_argument("--prompts_csv", default="dataset/anchor_sets/family_prompts.csv")
    parser.add_argument("--results_dir", default="results/")
    parser.add_argument("--traces_from", default=None, help="Model whose think rollouts are the prefill")
    parser.add_argument("--n", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max_rounds", type=int, default=5)
    args = parser.parse_args()

    out_dir = os.path.join(args.results_dir, args.model_name, "dataset", "family", args.mode)
    out_path = os.path.join(out_dir, "all_rollouts.csv")
    if os.path.exists(out_path):
        print(f"Already generated: {out_path}")
        return
    os.makedirs(out_dir, exist_ok=True)
    prompts = pd.read_csv(args.prompts_csv, keep_default_na=False)

    import torch
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    # Two models with tensor parallelism in one container: the custom all-reduce kernel of vLLM fails.
    llm = LLM(model=args.model_name, tensor_parallel_size=torch.cuda.device_count(), gpu_memory_utilization=0.9,
              disable_custom_all_reduce=True)
    params = SamplingParams(max_tokens=args.max_new_tokens, temperature=args.temperature, skip_special_tokens=False)

    if args.mode == "prefill":
        traces = pd.read_csv(os.path.join(args.results_dir, args.traces_from, "dataset", "family", "think", "all_rollouts.csv"),
                             keep_default_na=False)
        threads = [tokenizer.apply_chat_template([{"role": "user", "content": r.prompt}], add_generation_prompt=True,
                                                 tokenize=False) + "<think>\n" + r.cot + "\n\n" for r in traces.itertuples()]
        outputs = llm.generate(threads, params)
        traces["source_output"] = traces["output"]
        traces["output"] = [tokenizer.decode(o.outputs[0].token_ids, skip_special_tokens=False) for o in outputs]
        traces["generated_text"] = traces["output"]
        traces["finish_reason"] = [o.outputs[0].finish_reason for o in outputs]
        traces.to_csv(out_path + ".tmp", index=False)
        os.replace(out_path + ".tmp", out_path)
        print(f"Saved {len(traces)} rollouts to {out_path}")
        return

    threads = {}
    for row in prompts.itertuples():
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": row.prompt}], add_generation_prompt=True, tokenize=False)
        if args.mode == "nothink":
            text += "\n</think>\n\n" if text.endswith("<think>\n") else "<think>\n\n</think>\n\n"
        threads[row.prompt_idx] = text
    opens_think = next(iter(threads.values())).endswith("<think>\n")

    rows = {p: [] for p in threads}
    for round_idx in range(args.max_rounds):
        todo = [p for p in threads for _ in range(args.n - len(rows[p]))]
        if not todo:
            break
        print(f"Round {round_idx + 1}: {len(todo)} generations", flush=True)
        outputs = llm.generate([threads[p] for p in todo], params)
        for p, output in zip(todo, outputs):
            completion = output.outputs[0]
            text = tokenizer.decode(completion.token_ids, skip_special_tokens=False)
            cot, answer = "", text
            if args.mode == "think":
                match = re.match(r"(.*?</think>)(.*)", text, re.DOTALL)
                if not match:
                    continue
                cot, answer = match.group(1), match.group(2)
            rows[p].append({"cot": cot, "output": answer, "generated_text": text,
                            "finish_reason": completion.finish_reason})
    prompt_text = dict(zip(prompts["prompt_idx"], prompts["prompt"]))
    table = [{"prompt_idx": p, "prompt": prompt_text[p], "rollout": i, **r}
             for p, rs in rows.items() for i, r in enumerate(rs)]
    df = pd.DataFrame(table)
    df.to_csv(out_path + ".tmp", index=False)
    os.replace(out_path + ".tmp", out_path)
    short = sum(len(rs) < args.n for rs in rows.values())
    print(f"Saved {len(df)} rollouts to {out_path}. Template opens the reasoning block: {opens_think}. "
          f"Prompts with fewer than {args.n} valid rollouts: {short}. "
          f"Hit token limit: {(df['finish_reason'] == 'length').mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
