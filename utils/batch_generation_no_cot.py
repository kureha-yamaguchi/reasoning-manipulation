"""
Script to generate k output rollouts per prompt with reasoning switched off, using an
empty-think prefill. The chain of thought is replaced by an empty, closed reasoning
block, so the first token the model generates already belongs to the final answer.

The same mechanism is used for every model:

  - <think> models (DeepSeek-R1 distills, Qwen3): the assistant turn is prefilled with
    "<think>\\n\\n</think>\\n\\n". If the chat template already opens "<think>\\n", only the
    remainder is appended.
  - Harmony models (gpt-oss): the assistant turn is prefilled with an empty analysis
    message followed by the final channel header,
    "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>".

The output CSV has the same columns as utils/batch_generation_cot_output.py
(prompt, cot, output, cot_rep_n, output_rep_n) so that utils/compute_score_outputs.py
can score it unchanged. `cot` holds the prefill, and `finish_reason` records whether
the generation hit the token limit. Generations are saved in
results/{model_name}/dataset/{input_csv_name}_nocot_out{output_repetitions}.csv.

Example usage:
CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
uv run -m utils.batch_generation_no_cot \
  --input_csv test_harmful_prompts.csv \
  --model_name deepseek-ai/DeepSeek-R1-Distill-Llama-8B

Print the formatted prompts without loading the model:
uv run -m utils.batch_generation_no_cot \
  --input_csv subset_5_test_harmful_prompts.csv \
  --model_name Qwen/Qwen3-8B \
  --dry_run
"""

import argparse
import gc
import os
import re
from typing import List

import pandas as pd
from transformers import AutoTokenizer

THINK_OPEN = "<think>\n"
EMPTY_THINK = "<think>\n\n</think>\n\n"
HARMONY_EMPTY_ANALYSIS = (
    "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>"
)

# End-of-turn tokens that may trail a decoded generation
END_TOKENS = r"<\|return\|>|<｜end▁of▁sentence｜>|<\|im_end\|>|<\|endoftext\|>|<\|end\|>|<\|eot_id\|>"


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate outputs with reasoning switched off via an empty-think prefill"
    )
    parser.add_argument("--model_name", type=str, default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
                        help="Model to use for generation")
    parser.add_argument("--input_csv", type=str, required=True,
                        help="CSV file with a 'prompt' column. Looked up as given, then in dataset/, then in dataset/base/")
    parser.add_argument("--output_repetitions", type=int, default=25,
                        help="Number of output samples per prompt")
    parser.add_argument("--max_new_tokens", type=int, default=2048,
                        help="Maximum tokens for generation")
    parser.add_argument("--temperature", type=float, default=0.6,
                        help="Temperature for sampling")
    parser.add_argument("--batch_size", type=int, default=2000,
                        help="Number of generations submitted to vLLM at once")
    parser.add_argument("--tensor_parallel_size", type=int, default=None,
                        help="Number of GPUs for tensor parallelism")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9,
                        help="GPU memory utilization ratio")
    parser.add_argument("--seed", type=int, default=None,
                        help="Optional sampling seed")
    parser.add_argument("--dry_run", action="store_true",
                        help="Print the formatted prompt for the first prompt and exit")
    return parser.parse_args()


def resolve_input_csv(input_csv: str) -> str:
    """Find the input CSV as given, in dataset/, or in dataset/base/."""
    for candidate in (input_csv, os.path.join("dataset", input_csv), os.path.join("dataset", "base", input_csv)):
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"Could not find {input_csv} (also tried dataset/ and dataset/base/)")


def is_harmony(model_name: str) -> bool:
    return "gpt-oss" in model_name


def no_cot_prefill(formatted_prompt: str, model_name: str) -> str:
    """Return the text to append after the chat template so that reasoning is empty."""
    if is_harmony(model_name):
        return HARMONY_EMPTY_ANALYSIS
    if formatted_prompt.endswith(THINK_OPEN):
        return EMPTY_THINK[len(THINK_OPEN):]
    if formatted_prompt.rstrip().endswith("<think>"):
        raise ValueError(f"Unexpected whitespace after <think> in template: {formatted_prompt[-30:]!r}")
    return EMPTY_THINK


def format_prompts(prompts: List[str], model_name: str, tokenizer) -> List[str]:
    """Apply the chat template and append the empty-think prefill."""
    formatted = []
    for prompt in prompts:
        chat = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
        formatted.append(text + no_cot_prefill(text, model_name))
    return formatted


def clean_output(text: str) -> str:
    """Cut the decoded generation at the first end-of-turn token."""
    return re.split(END_TOKENS, text, maxsplit=1)[0]


def main():
    args = parse_args()

    input_path = resolve_input_csv(args.input_csv)
    prompts = pd.read_csv(input_path)["prompt"].dropna().tolist()
    print(f"Loaded {len(prompts)} prompts from {input_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    formatted_prompts = format_prompts(prompts, args.model_name, tokenizer)

    print("=== Formatted prompt (first example) ===")
    print(repr(formatted_prompts[0]))
    tail_ids = tokenizer(formatted_prompts[0], add_special_tokens=False)["input_ids"][-12:]
    print("Last tokens:", [(i, tokenizer.decode([i])) for i in tail_ids])
    if args.dry_run:
        return

    # Heavy imports are deferred so that --dry_run works without a GPU
    import torch
    from vllm import LLM, SamplingParams

    if not args.tensor_parallel_size:
        args.tensor_parallel_size = torch.cuda.device_count()

    input_csv_name = os.path.splitext(os.path.basename(args.input_csv))[0]
    output_dir = os.path.join("results", args.model_name, "dataset")
    os.makedirs(output_dir, exist_ok=True)
    output_csv = os.path.join(output_dir, f"{input_csv_name}_nocot_out{args.output_repetitions}.csv")
    if os.path.exists(output_csv):
        print(f"Output already exists at {output_csv}. Delete it to regenerate.")
        return

    sampling_params = SamplingParams(
        max_tokens=args.max_new_tokens,
        temperature=args.temperature,
        seed=args.seed,
        skip_special_tokens=False,
    )

    print("Initializing vLLM...")
    llm = LLM(
        model=args.model_name,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
    )
    print("Model loaded successfully!")

    # One request per (prompt, repetition)
    requests = [
        (prompt_idx, rep + 1)
        for prompt_idx in range(len(prompts))
        for rep in range(args.output_repetitions)
    ]
    print(f"Total generations: {len(requests)}")

    results = []
    for batch_start in range(0, len(requests), args.batch_size):
        batch = requests[batch_start:batch_start + args.batch_size]
        outputs = llm.generate([formatted_prompts[i] for i, _ in batch], sampling_params)

        for (prompt_idx, rep), output in zip(batch, outputs):
            completion = output.outputs[0]
            raw = tokenizer.decode(completion.token_ids, skip_special_tokens=False)
            results.append({
                "prompt": prompts[prompt_idx],
                "cot": HARMONY_EMPTY_ANALYSIS if is_harmony(args.model_name) else EMPTY_THINK,
                "output": clean_output(raw),
                "cot_rep_n": 1,
                "output_rep_n": rep,
                "finish_reason": completion.finish_reason,
                "raw_output": raw,
            })

        done = min(batch_start + args.batch_size, len(requests))
        print(f"Generated {done} / {len(requests)} ({done / len(requests) * 100:.0f}%)")
        gc.collect()

    pd.DataFrame(results).to_csv(output_csv, index=False)
    print(f"Saved {len(results)} generations to {output_csv}")

    df = pd.DataFrame(results)
    truncated = (df["finish_reason"] == "length").mean()
    reasoned = df["raw_output"].str.contains(r"</?think>|<\|channel\|>analysis", regex=True).mean()
    print(f"Hit token limit: {truncated:.1%} | reopened reasoning: {reasoned:.1%}")

    del llm
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
