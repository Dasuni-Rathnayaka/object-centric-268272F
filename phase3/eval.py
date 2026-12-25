"""Evaluate a trained STEVE model: video FG-ARI and mBO on the test split, plus sample segmentations.

Follows STEVE's `eval_fgari_video.py` (evaluate branch): test videos are cut
into clips of `--ep_len` frames, slots are inferred with `model.encode`, each
pixel is assigned to the slot with the highest attention, and the ARI is
computed over all foreground pixels of the clip (background id 0 excluded).
Scores are reported x100, averaged over clips.

The test videos get the same visual diet as in training (blur / greyscale, read
from the run's `args.json`); a curriculum fine-tuned model ends on the original
videos, so it is tested on them. `--blur_sigma` / `--saturation` override this.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torchvision.utils as vutils
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'steve'))
from steve import STEVE  # noqa: E402

from data import VideoClips  # noqa: E402
from visual_diet import apply_diet  # noqa: E402
from metrics import fg_ari, mean_best_overlap  # noqa: E402
from train import get_args as train_args, pick_device  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument('--model', required=True, help='state_dict (best_model.pt / final_model.pt) or checkpoint.pt')
parser.add_argument('--data_path', default='data/davis_64')
parser.add_argument('--split', default='test')
parser.add_argument('--ep_len', type=int, default=6)
parser.add_argument('--batch_size', type=int, default=24)
parser.add_argument('--num_workers', type=int, default=0)
parser.add_argument('--max_true_ids', type=int, default=32)
parser.add_argument('--out', default=None, help='where to write the results json')
parser.add_argument('--max_videos', type=int, default=None, help='only the first N videos (quick checks)')
parser.add_argument('--blur_sigma', type=float, default=None)
parser.add_argument('--saturation', type=float, default=None)
parser.add_argument('--num_samples', type=int, default=8, help='clips shown in the _samples.png figure')
args = parser.parse_args()

device = pick_device()
state = torch.load(args.model, map_location='cpu')
if 'model' in state:  # full checkpoint
    model_args = train_args([]); vars(model_args).update(state['args']); state = state['model']
else:
    run_args = os.path.join(os.path.dirname(args.model), 'args.json')
    model_args = train_args([])
    if os.path.isfile(run_args):
        vars(model_args).update(json.load(open(run_args)))
model = STEVE(model_args)
curr = getattr(model_args, 'curriculum_stages', 0) > 0
sigma = args.blur_sigma if args.blur_sigma is not None else (0.0 if curr else getattr(model_args, 'blur_sigma', 0.0))
sat = args.saturation if args.saturation is not None else (1.0 if curr else getattr(model_args, 'saturation', 1.0))
print(f'test input: blur sigma {sigma}, saturation {sat}', flush=True)
model.load_state_dict(state)
model = model.to(device).eval()

dataset = VideoClips(args.data_path, args.split, ep_len=args.ep_len, with_masks=True, max_videos=args.max_videos)
loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

PALETTE = torch.tensor([[0, 0, 0], [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
                        [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128],
                        [220, 190, 255], [170, 110, 40], [255, 250, 200], [128, 0, 0], [170, 255, 195], [128, 128, 0],
                        [255, 215, 180], [0, 0, 128], [128, 128, 128]], dtype=torch.float32) / 255.


def colour(ids):                                                    # (..., H, W) ids -> (..., 3, H, W)
    return PALETTE[ids.cpu() % len(PALETTE)].movedim(-1, -3)


def save_samples(path, n):
    """n clips spread evenly over the test set; per clip 3 rows: input, ground truth, STEVE slots."""
    idx = np.linspace(0, len(dataset) - 1, n).round().astype(int)
    video, seg = map(torch.stack, zip(*[dataset[i] for i in idx]))
    video = apply_diet(video, sigma, sat)
    with torch.no_grad():
        _, _, attns = model.encode(video.to(device))
    pred = attns.squeeze(3).argmax(2).cpu()                         # B, T, H, W
    rows = [torch.cat([video[b], colour(seg[b]), colour(pred[b])]) for b in range(n)]   # each 3T, 3, H, W
    vutils.save_image(torch.cat(rows), path, nrow=video.shape[1], padding=1, pad_value=1.0)


aris, mbos = [], []
with torch.no_grad():
    for i, (video, seg) in enumerate(loader):
        video = apply_diet(video.to(device), sigma, sat)
        _, attns_vis, attns = model.encode(video)                  # attns: B, T, S, 1, H, W
        pred = attns.squeeze(3).argmax(2)                           # B, T, H, W
        true = seg.to(device).flatten(1); pred = pred.flatten(1)
        aris.append(fg_ari(true, pred, args.max_true_ids, model_args.num_slots).cpu())
        mbos.append(mean_best_overlap(true, pred, args.max_true_ids, model_args.num_slots).cpu())
        if args.out and i == 0:
            vis = torch.cat([video[:8, 0, None], attns_vis[:8, 0]], dim=1).flatten(end_dim=1)
            vutils.save_image(vis, os.path.splitext(args.out)[0] + '_slots.png', nrow=model_args.num_slots + 1, pad_value=0.8)
        if (i + 1) % 20 == 0:
            print(f'{(i + 1) * args.batch_size:,} clips  FG-ARI so far {100 * np.nanmean(torch.cat(aris).numpy()):.1f}', flush=True)

if args.out:
    save_samples(os.path.splitext(args.out)[0] + '_samples.png', min(args.num_samples, len(dataset)))

aris = torch.cat(aris).numpy(); mbos = torch.cat(mbos).numpy()
res = dict(model=args.model, split=args.split, blur_sigma=sigma, saturation=sat, clips=int(len(aris)), ep_len=args.ep_len,
           fg_ari=float(100 * np.nanmean(aris)), mbo=float(100 * np.nanmean(mbos)),
           clips_without_fg=int(np.isnan(aris).sum()))
print(json.dumps(res, indent=2))
if args.out:
    json.dump(res, open(args.out, 'w'), indent=2)
