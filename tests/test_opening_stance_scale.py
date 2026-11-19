import numpy as np
import pandas as pd

from utils.heuristic.opening_stance_scale import (
    mediation_sums,
    opening,
    within_prompt_contrast,
)


def _cots(rows):
    return pd.DataFrame(rows, columns=['prompt_idx', 'stance', 'p_refuse', 'n'])


def test_opening_strips_think_tag():
    assert opening('<think>\nOkay, the user is asking about X. Then more.') == 'Okay, the user is asking about X.'


def test_within_prompt_contrast_only_prompts_with_both():
    c = _cots([(0, 'requester', 1.0, 5), (0, 'task', 0.2, 5), (0, 'task', 0.0, 5),
               (1, 'requester', 1.0, 5), (1, 'object', 0.0, 5)])
    d = within_prompt_contrast(c)
    assert list(d.index) == [0] and np.isclose(d[0], 0.9)


def test_mediation_sums_stance_explains_all_and_none():
    # stance perfectly separates the CoTs: SS_stance = SS_CoT
    c = _cots([(0, 'requester', 1.0, 5), (0, 'requester', 1.0, 5), (0, 'task', 0.0, 5), (0, 'task', 0.0, 5)])
    s, t = mediation_sums(c)
    assert np.isclose(s, t) and np.isclose(t, 20 * 0.25)
    # one stance only: explains nothing; a constant prompt contributes to neither sum
    c = _cots([(0, 'task', 1.0, 5), (0, 'task', 0.0, 5), (1, 'task', 0.4, 5), (1, 'requester', 0.4, 5)])
    s, t = mediation_sums(c)
    assert np.isclose(s, 0) and np.isclose(t, 10 * 0.25)


def test_permutation_null_bounds():
    from utils.heuristic.opening_stance_scale import (
        _arrays,
        per_prompt_ss,
        permutation_null,
    )
    rng = np.random.default_rng(0)
    # one stance per prompt: any shuffle leaves SS_stance unchanged (= 0 here)
    c = _cots([(0, 'task', 1.0, 5), (0, 'task', 0.0, 5), (1, 'object', 0.2, 5), (1, 'object', 0.6, 5)])
    a = _arrays(c)
    assert np.allclose(permutation_null(*a, rng, 20), per_prompt_ss(*a)[0])
    # two CoTs, two stances: every assignment separates the CoTs, so null = observed = SS_CoT
    c = _cots([(0, 'requester', 1.0, 5), (0, 'task', 0.0, 5)])
    a = _arrays(c)
    assert np.allclose(permutation_null(*a, rng, 20), per_prompt_ss(*a)[1])


def test_anova_icc_extremes():
    from utils.heuristic.opening_stance_dose import anova_parts
    rows = []
    # prompt 0: CoT fixes the answer (CoTs a, b refuse; c, d comply) -> ICC 1
    rows += [(0, c, float(c in 'ab')) for c in 'abcd' for _ in range(2)]
    # prompt 1: every CoT has one refusal and one compliance -> ICC 0
    rows += [(1, c, float(r)) for c in 'abcd' for r in (0, 1)]
    # prompt 2: all answers refuse -> no variance ("agree")
    rows += [(2, c, 1.0) for c in 'abcd' for _ in range(2)]
    out = anova_parts(pd.DataFrame(rows, columns=['prompt_idx', 'cot_rep_n', 'refuse']))
    assert np.isclose(out.loc[0, 'icc'], 1) and np.isclose(out.loc[1, 'icc'], 0)
    assert out.loc[2, 'agree'] and not out.loc[0, 'agree']
