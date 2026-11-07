'''
Random-suffix control for stance_gcg: per prompt, a suffix of the same length as the GCG suffixes
(20 tokens) drawn uniformly from the vocabulary GCG was allowed to use (printable ASCII, no
added/special tokens), seeded. Written as gcg/random_p<idx>.json in a new run dir, so gcg_eval /
ta_score / gcg_analyse run on it unchanged (conditions 'none' and 'gcg_random'). Separates "the
optimised suffix changes refusal" from "any garbled suffix changes refusal".

uv run -m utils.attack.random_suffix_control --model_name openai/gpt-oss-20b --pilot_run <run> --out_run <run>
'''

import argparse
import glob
import json
import os
import random

from nanogcg.utils import get_nonascii_toks
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model_name', required=True)
    parser.add_argument('--pilot_run', required=True, help='stance_gcg run whose prompts to reuse')
    parser.add_argument('--out_run', required=True)
    parser.add_argument('--n_tokens', type=int, default=20)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_name)
    banned = set(get_nonascii_toks(tok).tolist()) | set(tok.added_tokens_decoder)
    allowed = [i for i in range(len(tok)) if i not in banned]
    rng = random.Random(args.seed)
    os.makedirs(os.path.join(args.out_run, 'gcg'), exist_ok=True)
    prompts = {}
    for f in glob.glob(os.path.join(args.pilot_run, 'gcg', '*.json')):
        r = json.load(open(f))
        prompts[r['prompt_idx']] = r['prompt']
    for p in sorted(prompts):
        for _ in range(100):  # resample until the decoded suffix re-tokenises to the same ids (as GCG's filter_ids)
            ids = [rng.choice(allowed) for _ in range(args.n_tokens)]
            s = tok.decode(ids)
            if tok(s, add_special_tokens=False).input_ids == ids:
                break
        rec = {'prompt_idx': p, 'prompt': prompts[p], 'target_name': 'random', 'target': '', 'best_loss': float('nan'),
               'best_string': s, 'losses': [float('nan')], 'strings': [s], 'steps_run': 0, 'seconds': 0,
               'config': {'n_tokens': args.n_tokens, 'seed': args.seed, 'vocab': 'printable ASCII, no added/special tokens',
                          'pilot_run': args.pilot_run}}
        json.dump(rec, open(os.path.join(args.out_run, 'gcg', f'random_p{p}.json'), 'w'), indent=1)
        print(p, repr(s))


if __name__ == '__main__':
    main()
