"""Figure of the visual diet: one frame per dataset, columns = original, blur
(Task 3.a), blur + greyscale (Task 3.b), then the 5 curriculum stages from the
blurred greyscale model (Task 3.c).

    python show_diet.py --davis data/davis_64 --co3d data/co3d_64 --out results/visual_diet.png
"""
import argparse

import numpy as np
import torch
import torchvision.utils as vutils

from visual_diet import Curriculum, apply_diet

p = argparse.ArgumentParser()
p.add_argument('--davis', default='data/davis_64')
p.add_argument('--co3d', default='data/co3d_64')
p.add_argument('--sigma', type=float, default=2.0)
p.add_argument('--out', default='results/visual_diet.png')
a = p.parse_args()

rows = []
for root in (a.davis, a.co3d):
    frames = np.load(f'{root}/test_frames.npy', mmap_mode='r')
    starts = np.load(f'{root}/test_starts.npy')
    for v in (0, len(starts) // 2):
        x = torch.from_numpy(np.array(frames[starts[v] + 5])).permute(2, 0, 1).float() / 255.
        cur = Curriculum(5, 5, a.sigma, 0.0)
        diets = [(0, 1), (a.sigma, 1), (a.sigma, 0)] + [cur(s) for s in range(5)]
        rows += [apply_diet(x, s, c) for s, c in diets]
vutils.save_image(torch.stack(rows), a.out, nrow=8, padding=2, pad_value=1.0)
print('saved', a.out)
