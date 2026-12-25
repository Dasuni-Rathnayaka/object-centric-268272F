"""Segmentation metrics: FG-ARI and mBO (batched, PyTorch).

Both work on whole clips: all T*H*W pixels of a clip form one clustering, so a
slot must keep tracking the same object over time to score well (this is how
STEVE's `eval_fgari_video.py` computes video FG-ARI).

    true_ids : (B, N) int  ground-truth instance id per pixel, 0 = background
    pred_ids : (B, N) int  predicted slot index per pixel (argmax over slots)
"""
import torch
import torch.nn.functional as F


def fg_ari(true_ids, pred_ids, num_true, num_pred):
    """Adjusted Rand Index over foreground pixels (true id != 0).

    Returns (B,) ARI values; NaN for clips without any foreground pixel.
    Matches `ari.py` from the STEVE evaluate branch (perfect-agreement case = 1).
    """
    fg = (true_ids != 0).float()
    t = F.one_hot(true_ids, num_true).float() * fg[..., None]   # B, N, Ct
    p = F.one_hot(pred_ids, num_pred).float() * fg[..., None]   # B, N, Cp
    table = torch.einsum('bnc,bnk->bck', t, p).cpu().double()    # B, Ct, Cp (float64 on CPU)

    a = table.sum(2)
    b = table.sum(1)
    n = a.sum(1)
    comb = lambda x: x * (x - 1) / 2
    comb_table = comb(table).sum((1, 2))
    comb_a = comb(a).sum(1)
    comb_b = comb(b).sum(1)
    comb_n = comb(n)

    expected = comb_a * comb_b / comb_n.clamp(min=1)
    maximum = 0.5 * (comb_a + comb_b)
    ari = (comb_table - expected) / (maximum - expected)
    perfect = (comb_a == comb_b) & (comb_b == comb_n) & (comb_n == comb_table)
    ari = torch.where(perfect, torch.ones_like(ari), ari)
    return torch.where(n > 0, ari, torch.full_like(ari, float('nan')))


def mean_best_overlap(true_ids, pred_ids, num_true, num_pred):
    """mBO: each ground-truth object (id != 0) is matched to the predicted
    mask with the highest IoU; average those IoUs over objects in the clip.

    Returns (B,) values; NaN for clips without any ground-truth object.
    """
    t = F.one_hot(true_ids, num_true).float()[..., 1:]           # B, N, Ct-1 (drop background)
    p = F.one_hot(pred_ids, num_pred).float()                    # B, N, Cp
    inter = torch.einsum('bnc,bnk->bck', t, p).cpu()
    union = t.sum(1).cpu()[:, :, None] + p.sum(1).cpu()[:, None, :] - inter
    iou = inter / union.clamp(min=1)
    best = iou.max(2).values                                     # B, Ct-1
    present = t.sum(1).cpu() > 0
    return (best * present).sum(1) / present.sum(1).float()     # NaN if no objects
