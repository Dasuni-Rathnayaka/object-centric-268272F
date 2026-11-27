"""Datasets for STEVE on pre-processed MOVi videos.

`prepare_movi.py` stores each split as two uint8 arrays:
    <split>_video.npy : (N, T, H, W, 3)   RGB frames
    <split>_seg.npy   : (N, T, H, W)      instance ids, 0 = background

Like the original STEVE `GlobVideoDataset`, every video is chunked into
non-overlapping clips ("episodes") of `ep_len` consecutive frames.
"""
import os

import numpy as np
import torch
from torch.utils.data import Dataset


class MoviClips(Dataset):
    def __init__(self, root, split, ep_len=3, with_masks=False, max_videos=None):
        self.video = np.load(os.path.join(root, f'{split}_video.npy'), mmap_mode='r')
        self.seg = np.load(os.path.join(root, f'{split}_seg.npy'), mmap_mode='r') if with_masks else None
        self.with_masks = with_masks
        self.ep_len = ep_len

        num_videos, num_frames = self.video.shape[:2]
        if max_videos is not None:
            num_videos = min(num_videos, max_videos)
        clips_per_video = num_frames // ep_len
        self.index = [(v, c * ep_len) for v in range(num_videos) for c in range(clips_per_video)]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        v, t = self.index[idx]
        frames = np.array(self.video[v, t:t + self.ep_len])                   # T, H, W, 3
        video = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.  # T, 3, H, W
        if not self.with_masks:
            return video
        seg = torch.from_numpy(np.array(self.seg[v, t:t + self.ep_len], dtype=np.int64))  # T, H, W
        return video, seg
