"""Check our batched FG-ARI against the reference implementation shipped
with STEVE (evaluate branch, ari.py, copied below) and sanity-check mBO.

Run:  python -m pytest tests/  (or python tests/test_metrics.py)
"""
import os
import sys

import numpy as np
import torch
from scipy.special import comb

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from metrics import fg_ari, mean_best_overlap  # noqa: E402


# ---- reference: STEVE evaluate branch, ari.py ----
def _compute_ari(table):
    a = table.sum(axis=1); b = table.sum(axis=0); n = a.sum()
    comb_a = comb(a, 2).sum(); comb_b = comb(b, 2).sum(); comb_n = comb(n, 2); comb_table = comb(table, 2).sum()
    if comb_b == comb_a == comb_n == comb_table:
        return 1.0
    return (comb_table - comb_a * comb_b / comb_n) / (0.5 * (comb_a + comb_b) - (comb_a * comb_b) / comb_n)


def _reference_fg_ari(true_ids, pred_ids, num_true, num_pred):
    out = []
    for tr, pr in zip(true_ids, pred_ids):
        t = torch.nn.functional.one_hot(tr, num_true)[:, 1:].T.byte()   # drop background like STEVE
        p = torch.nn.functional.one_hot(pr, num_pred).T.byte()
        table = (t[:, None] & p[None]).sum(-1)
        out.append(_compute_ari(table.numpy()))
    return np.array(out)


def test_fg_ari_matches_reference():
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        B, N, Ct, Cp = 4, 600, 7, 11
        true_ids = torch.randint(0, Ct, (B, N), generator=g)
        # make predictions partly correlated with ground truth
        pred_ids = torch.where(torch.rand(B, N, generator=g) < 0.6, true_ids % Cp, torch.randint(0, Cp, (B, N), generator=g))
        ours = fg_ari(true_ids, pred_ids, Ct, Cp).numpy()
        ref = _reference_fg_ari(true_ids, pred_ids, Ct, Cp)
        np.testing.assert_allclose(ours, ref, atol=1e-9)


def test_fg_ari_perfect_and_permutation_invariant():
    true_ids = torch.tensor([[0, 1, 1, 2, 2, 3, 0, 0]])
    pred_ids = torch.tensor([[5, 4, 4, 0, 0, 9, 1, 2]])  # relabelled, background ignored
    assert fg_ari(true_ids, pred_ids, 4, 10).item() == 1.0


def test_mbo():
    true_ids = torch.tensor([[0, 0, 1, 1, 2, 2, 2, 2]])
    pred_ids = torch.tensor([[0, 0, 1, 1, 1, 2, 2, 2]])
    # obj1 best IoU = 2/3 (pred1), obj2 best IoU = 3/4 (pred2)
    assert abs(mean_best_overlap(true_ids, pred_ids, 3, 3).item() - (2 / 3 + 3 / 4) / 2) < 1e-6


if __name__ == '__main__':
    test_fg_ari_matches_reference(); test_fg_ari_perfect_and_permutation_invariant(); test_mbo()
    print('all metric tests passed')
