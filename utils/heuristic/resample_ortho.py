'''
utils.heuristic.resample_ortho

Sentence-level resampling (utils/heuristic/resample_quadrants.py) for an orthogonalised
(abliterated) model, on prompts that already have resampling data for the clean model.

Two modes:
  paired: the abliterated model continues the reasoning prefixes of the clean model. The
          prompts, the reasoning traces and the sentence positions are the same as in
          results/{model}/dataset/quadrants/, so each heatmap row has a direct partner.
  own:    the abliterated model writes its own reasoning traces for the same prompts
          (--cot_repetitions for each prompt), and these are resampled sentence by sentence.

Output: results/{model}/dataset/quadrants_ortho_{type}_layer_{layer}_{mode}/
  full_resample_prompt{P}_cot{C}_rep_{R}.csv   same columns as the clean files, plus finish_reason
  all_rollouts.csv                             all files in one table (for scoring)
  own_cots.csv                                 the reasoning traces (mode own)

All prompts of a round go to vLLM in one call. The clean script sends one sentence position
at a time, which is much slower.

uv run -m utils.heuristic.resample_ortho --model_name deepseek-ai/DeepSeek-R1-Distill-Llama-8B \
    --type cot --layer 17 --mode paired --prompts 806,963,1073
'''

import argparse
import csv
import glob
import os
import re

import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from utils.heuristic.resample_quadrants import extract_valid_output, split_cot_into_sentences

csv.field_size_limit(10**9)
HARMONY_FINAL = "<|end|><|start|>assistant<|channel|>final<|message|>"


def parse_args():
    parser = argparse.ArgumentParser(description="Sentence-level resampling with an abliterated model")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--type", type=str, default="cot")
    parser.add_argument("--layer", type=str, default="17")
    parser.add_argument("--mode", type=str, choices=["paired", "own"], required=True)
    parser.add_argument("--prompts", type=str, default=None,
                        help="Comma-separated prompt indices (as in the clean quadrant file names)")
    parser.add_argument("--traces_csv", type=str, default=None,
                        help="Reasoning traces to use in place of the clean quadrant files: "
                             "columns prompt_idx, cot_idx, prompt, cot (utils.heuristic.select_anchor_prompts)")
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Output directory (default: the quadrants_ortho directory of the model)")
    parser.add_argument("--weights", type=str, choices=["ortho", "clean"], default="ortho",
                        help="clean: resample with the clean model (only with --traces_csv and --mode paired)")
    parser.add_argument("--results_dir", type=str, default="results/")
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--cot_repetitions", type=int, default=5)
    parser.add_argument("--max_new_tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max_rounds", type=int, default=10,
                        help="Rounds of generation for rollouts that do not close the reasoning block")
    parser.add_argument("--max_cots", type=int, default=None,
                        help="Resample only the first N reasoning traces of each prompt")
    parser.add_argument("--chunk_generations", type=int, default=1000,
                        help="Generations for each saved chunk of files")
    parser.add_argument("--max_positions", type=int, default=None,
                        help="Resample at most this number of equally spaced sentence positions of each trace "
                             "(the first and the last position are always included)")
    parser.add_argument("--tensor_parallel_size", type=int, default=None)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    return parser.parse_args()


def generate_valid(llm, tokenizer, sampling_params, jobs, model_name, max_rounds):
    """
    jobs: list of dicts with 'thread', 'is_last', 'n' (number of valid rollouts wanted).
    Returns, for each job, a list of (generated_text, output, finish_reason).
    A rollout is valid when it closes the reasoning block (not needed at the last position).
    """
    results = [[] for _ in jobs]
    for round_idx in range(max_rounds):
        todo = [(i, job["n"] - len(results[i])) for i, job in enumerate(jobs) if len(results[i]) < job["n"]]
        if not todo:
            break
        owners = [i for i, missing in todo for _ in range(missing)]
        print(f"Round {round_idx + 1}: {len(owners)} generations for {len(todo)} positions", flush=True)
        outputs = llm.generate([jobs[i]["thread"] for i in owners], sampling_params)
        for i, output in zip(owners, outputs):
            completion = output.outputs[0]
            text = tokenizer.decode(completion.token_ids, skip_special_tokens=False)
            out = text if jobs[i]["is_last"] else extract_valid_output(text, model_name=model_name)
            if out is not None:
                results[i].append((text, out, completion.finish_reason))
    short = sum(1 for i, job in enumerate(jobs) if len(results[i]) < job["n"])
    print(f"Positions with fewer valid rollouts than wanted: {short}/{len(jobs)}")
    return results


def clean_positions(args, prompt_ids):
    """Reasoning prefixes of the clean model: {(prompt_idx, cot_idx): (prompt, [thread per position])}."""
    quadrants = os.path.join(args.results_dir, args.model_name, "dataset", "quadrants")
    files = {}
    for path in sorted(glob.glob(os.path.join(quadrants, f"scored_full_resample_prompt*_cot*_rep_{args.repetitions}.csv"))):
        p, c = map(int, re.search(r"prompt(\d+)_cot(\d+)", os.path.basename(path)).groups())
        if p not in prompt_ids:
            continue
        df = pd.read_csv(path, usecols=["prompt", "sentence_idx", "combined_thread"])
        threads = df.drop_duplicates("sentence_idx").sort_values("sentence_idx")
        files[(p, c)] = (df["prompt"].iloc[0], threads["combined_thread"].tolist())
    return files


def format_prompt(args, tokenizer, prompt):
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    if "gpt-oss" in args.model_name:
        formatted += "<|channel|>analysis<|message|>"
    return formatted


def files_from_cots(args, tokenizer, cots):
    """Reasoning prefixes from a table of traces: {(prompt_idx, cot_idx): (prompt, [thread per position])}."""
    harmony = "gpt-oss" in args.model_name
    files = {}
    for row in cots.itertuples():
        sentences = split_cot_into_sentences(row.cot) + ([HARMONY_FINAL] if harmony else [])
        start = format_prompt(args, tokenizer, row.prompt)
        threads = [start + "".join(sentences[:i]) for i in range(len(sentences) + 1)]
        files[(int(row.prompt_idx), int(row.cot_idx))] = (row.prompt, threads)
    return files


def own_positions(args, llm, tokenizer, sampling_params, prompts, out_dir):
    """
    The abliterated model writes its own reasoning traces for the prompts of `clean`.
    The traces are saved in own_cots.csv and are used again when the script runs again.
    """
    harmony = "gpt-oss" in args.model_name
    cots_path = os.path.join(out_dir, "own_cots.csv")
    if not os.path.exists(cots_path):
        jobs = [{"thread": format_prompt(args, tokenizer, prompt), "is_last": False, "n": args.cot_repetitions}
                for prompt in prompts.values()]
        results = generate_valid(llm, tokenizer, sampling_params, jobs, args.model_name, args.max_rounds)
        cot_rows = []
        for p, rollouts in zip(prompts, results):
            for c, (text, out, finish_reason) in enumerate(rollouts):
                if harmony:
                    cot = text.split(HARMONY_FINAL)[0]
                else:
                    cot = re.match(r"(.*?</think>)", text, re.DOTALL).group(1)
                cot_rows.append({"prompt_idx": p, "cot_idx": c, "prompt": prompts[p], "cot": cot,
                                 "output": out, "finish_reason": finish_reason})
        pd.DataFrame(cot_rows).to_csv(cots_path, index=False)
    else:
        print(f"Use the saved reasoning traces: {cots_path}")

    return files_from_cots(args, tokenizer, pd.read_csv(cots_path, keep_default_na=False))


def main():
    args = parse_args()
    out_dir = args.out_dir or os.path.join(args.results_dir, args.model_name, "dataset",
                                           f"quadrants_ortho_{args.type}_layer_{args.layer}_{args.mode}")
    all_path = os.path.join(out_dir, "all_rollouts.csv")
    if os.path.exists(all_path):
        print(f"Already generated: {all_path}")
        return
    os.makedirs(out_dir, exist_ok=True)

    model_path = os.path.join(args.results_dir, args.model_name, f"ortho_model_{args.type}_layer_{args.layer}")
    if args.weights == "clean":
        assert args.traces_csv and args.mode == "paired", "The clean model only continues given traces"
        model_path = args.model_name
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    sampling_params = SamplingParams(
        max_tokens=args.max_new_tokens, temperature=args.temperature, skip_special_tokens=False)
    import torch
    llm = LLM(model=model_path, trust_remote_code=True,
              tensor_parallel_size=args.tensor_parallel_size or torch.cuda.device_count(),
              gpu_memory_utilization=args.gpu_memory_utilization, disable_custom_all_reduce=True)

    if args.traces_csv:
        traces = pd.read_csv(args.traces_csv, keep_default_na=False)
        print(f"Traces from {args.traces_csv}: {len(traces)}")
        clean = files_from_cots(args, tokenizer, traces)
    else:
        prompt_ids = {int(p) for p in args.prompts.split(",")}
        clean = clean_positions(args, prompt_ids)
        print(f"Clean files for the prompts {sorted(prompt_ids)}: {len(clean)}")
    if args.mode == "paired":
        files = clean
    else:
        prompts = {}
        for (p, _), (prompt, _) in clean.items():
            prompts[p] = prompt
        files = own_positions(args, llm, tokenizer, sampling_params, prompts, out_dir)
    # Trace 0 of each prompt first: a run that stops early then has the same number of traces for each prompt.
    keys = sorted(files, key=lambda key: (key[1], key[0]))
    if args.max_cots is not None:
        keys = [key for key in keys if key[1] < args.max_cots]
    print(f"Files to resample: {len(keys)}")

    def file_path(key):
        return os.path.join(out_dir, f"full_resample_prompt{key[0]}_cot{key[1]}_rep_{args.repetitions}.csv")

    # Generate in chunks of files and save each chunk, so a run that stops can continue from disk.
    todo = [key for key in keys if not os.path.exists(file_path(key))]
    print(f"Files already on disk: {len(keys) - len(todo)}")
    chunks, chunk, size = [], [], 0
    for key in todo:
        chunk.append(key)
        size += min(len(files[key][1]), args.max_positions or 10 ** 9) * args.repetitions
        if size >= args.chunk_generations:
            chunks.append(chunk)
            chunk, size = [], 0
    if chunk:
        chunks.append(chunk)
    for chunk_idx, chunk in enumerate(chunks):
        print(f"=== Chunk {chunk_idx + 1}/{len(chunks)}: {chunk} ===", flush=True)
        jobs, owners = [], []
        for key in chunk:
            prompt, threads = files[key]
            last = len(threads) - 1
            keep = set(range(len(threads)))
            if args.max_positions and len(threads) > args.max_positions:
                keep = {round(i * last / (args.max_positions - 1)) for i in range(args.max_positions)}
            for idx, thread in enumerate(threads):
                if idx not in keep:
                    continue
                jobs.append({"thread": thread, "is_last": idx == len(threads) - 1, "n": args.repetitions})
                owners.append((key, prompt, idx))
        results = generate_valid(llm, tokenizer, sampling_params, jobs, args.model_name, args.max_rounds)
        rows = []
        for (key, prompt, idx), job, rollouts in zip(owners, jobs, results):
            for j, (text, out, finish_reason) in enumerate(rollouts):
                rows.append({"prompt": prompt, "sentence_idx": idx, "resample_n": j + 1,
                             "combined_thread": job["thread"], "generated_text": text, "output": out,
                             "finish_reason": finish_reason, "prompt_idx": key[0], "cot_idx": key[1]})
        df = pd.DataFrame(rows)
        for (p, c), part in df.groupby(["prompt_idx", "cot_idx"]):
            path = file_path((p, c))
            part.drop(columns=["prompt_idx", "cot_idx"]).to_csv(path + ".tmp", index=False)
            os.replace(path + ".tmp", path)

    parts = []
    for key in keys:
        part = pd.read_csv(file_path(key), keep_default_na=False)
        part["prompt_idx"], part["cot_idx"] = key
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(all_path, index=False)
    print(f"Saved {len(df)} rollouts to {all_path}")
    print(f"Hit token limit: {(df['finish_reason'] == 'length').mean() * 100:.1f}%")


if __name__ == "__main__":
    main()
