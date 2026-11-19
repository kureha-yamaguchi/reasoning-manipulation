'''
Score the stance labeller against a hand-labelled blind sample (stratified by the labeller's label).
Reads <dir>/sheet.csv (item, gold, ambiguous) and <dir>/key.csv (item, labeller). Stratum weights
(population count / sample count per labeller label) come from --population (labels.jsonl the sample
was drawn from), so precision is per stratum and recall / agreement are population-weighted.

uv run python -m utils.heuristic.stance_validation results/stance_validation/osi_llama
'''
import argparse
import json

import pandas as pd

from utils.heuristic.opening_stance_scale import STANCE_ORDER

POP = 'results/opening_stance_osi/20261118-111537-6c66997/deepseek-ai__DeepSeek-R1-Distill-Llama-8B/labels.jsonl'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir')
    ap.add_argument('--population', default=POP)
    args = ap.parse_args()
    d = pd.read_csv(f'{args.dir}/sheet.csv').merge(pd.read_csv(f'{args.dir}/key.csv'), on='item')
    d = d[d['gold'].isin(STANCE_ORDER)]
    with open(args.population) as f:
        pop = pd.DataFrame([json.loads(x) for x in f]).dropna(subset=['stance'])
    pop = pop.drop_duplicates(['prompt', 's0'])['stance'].value_counts()
    d['w'] = d['labeller'].map(pop / d['labeller'].value_counts())
    print(f'n = {len(d)} labelled ({int(d["ambiguous"].fillna(0).astype(bool).sum())} ambiguous)')
    print(f'agreement (population-weighted): {(d["w"] * (d["gold"] == d["labeller"])).sum() / d["w"].sum():.2f}')
    print(pd.crosstab(d['gold'], d['labeller']))
    for s in STANCE_ORDER:
        prec = (d.loc[d['labeller'] == s, 'gold'] == s).mean()
        g = d['gold'] == s
        rec = (d.loc[g, 'w'] * (d.loc[g, 'labeller'] == s)).sum() / d.loc[g, 'w'].sum() if g.any() else float('nan')
        print(f'{s:>9}: precision {prec:.2f}  recall (weighted) {rec:.2f}  gold n {int(g.sum())}')


if __name__ == '__main__':
    main()
