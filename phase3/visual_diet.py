"""Developmental "visual diet" applied to the input videos (Task 3).

Following Jinsi et al. (2023) and Cai et al. (2026, CATDiet), early visual input is
simulated with
  * low acuity : Gaussian blur of the 64x64 frames (standard deviation `sigma` pixels)
  * low colour sensitivity : the frames are de-saturated towards their luminance
    (`saturation` 1 = original colour, 0 = greyscale); the greyscale image is
    repeated over the 3 channels so the STEVE architecture is unchanged.

The transform is applied on the device to every clip, both as the model input and as
the reconstruction target, so the model is trained and tested only on the degraded
videos.

`Curriculum` gives the (sigma, saturation) for a fine-tuning step: training is split
into `stages` equal blocks, blur goes linearly from `sigma0` to 0 and saturation from
`sat0` to 1, so the last block sees the original videos.
"""
import math

import torch
import torch.nn.functional as F

LUMA = (0.299, 0.587, 0.114)                                  # ITU-R BT.601, as in torchvision rgb_to_grayscale


def gaussian_blur(x, sigma):
    """x: (..., C, H, W) in [0, 1]; separable Gaussian, kernel radius ceil(3 sigma), reflect padding."""
    if sigma <= 0:
        return x
    r = max(1, math.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    shape = x.shape
    y = x.reshape(-1, 1, *shape[-2:])
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode='reflect'), k.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, r, r), mode='reflect'), k.view(1, 1, -1, 1))
    return y.reshape(shape)


def desaturate(x, saturation):
    """x: (..., 3, H, W); saturation 1 keeps colour, 0 gives greyscale (in 3 channels)."""
    if saturation >= 1:
        return x
    w = torch.tensor(LUMA, dtype=x.dtype, device=x.device).view(3, 1, 1)
    grey = (x * w).sum(-3, keepdim=True).expand_as(x)
    return saturation * x + (1 - saturation) * grey


def apply_diet(x, sigma=0.0, saturation=1.0):
    return desaturate(gaussian_blur(x, sigma), saturation).clamp(0, 1)


class Curriculum:
    def __init__(self, total_steps, stages, sigma0, sat0):
        self.total, self.stages, self.sigma0, self.sat0 = total_steps, stages, sigma0, sat0

    def stage(self, step):
        return min(self.stages - 1, step * self.stages // max(1, self.total))

    def __call__(self, step):
        k = self.stage(step)
        frac = k / (self.stages - 1) if self.stages > 1 else 1.0
        return self.sigma0 * (1 - frac), self.sat0 + (1 - self.sat0) * frac
