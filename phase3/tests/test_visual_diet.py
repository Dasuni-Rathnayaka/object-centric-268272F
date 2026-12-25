"""Checks for visual_diet.py: blur against torchvision, greyscale, curriculum schedule."""
import os
import sys

import torch
import torchvision.transforms.functional as TF

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from visual_diet import Curriculum, apply_diet, desaturate, gaussian_blur  # noqa: E402

torch.manual_seed(0)
x = torch.rand(2, 3, 3, 64, 64)                                   # B, T, C, H, W

# blur = torchvision gaussian_blur with the same kernel size (reflect padding)
for sigma in (0.5, 1.0, 2.0):
    k = 2 * max(1, int(torch.tensor(3 * sigma).ceil())) + 1
    ref = TF.gaussian_blur(x.flatten(0, 1), [k, k], [sigma, sigma]).view_as(x)
    assert torch.allclose(gaussian_blur(x, sigma), ref, atol=1e-5), sigma
assert torch.equal(gaussian_blur(x, 0), x)

# saturation 0 = torchvision greyscale in all 3 channels, 1 = unchanged
g = desaturate(x, 0.0)
ref = TF.rgb_to_grayscale(x.flatten(0, 1)).view(2, 3, 1, 64, 64).expand_as(x)
assert torch.allclose(g, ref, atol=1e-3)            # torchvision uses 0.2989 for red
assert torch.equal(desaturate(x, 1.0), x)
assert apply_diet(x, 2.0, 0.0).shape == x.shape

# curriculum: 5 stages of 1k steps, from (2, 0) to (0, 1)
c = Curriculum(5000, 5, 2.0, 0.0)
assert c(0) == (2.0, 0.0) and c(999) == (2.0, 0.0)
assert c(1000) == (1.5, 0.25) and c(2500) == (1.0, 0.5)
assert c(4999) == (0.0, 1.0) and c(5000) == (0.0, 1.0)
print('visual_diet tests passed')
