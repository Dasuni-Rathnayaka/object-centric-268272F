"""Clip dataset over pre-processed videos of different lengths (DAVIS 2017).

`prepare_davis.py` stores each split as
    <split>_frames.npy : (F, H, W, 3) uint8   all frames of all videos, concatenated
    <split>_seg.npy    : (F, H, W)    uint8   instance ids per pixel, 0 = background
    <split>_starts.npy : (N + 1,)     int64   video v is frames[starts[v]:starts[v + 1]]
    <split>_names.json                        video names, in the same order

Like the original STEVE `GlobVideoDataset`, every video is cut into
non-overlapping clips ("episodes") of `ep_len` consecutive frames; leftover
frames at the end of a video are dropped.
"""
import json
import os

import numpy as np
import torch
from torch.utils.data import Dataset


class VideoClips(Dataset):
    def __init__(self, root, split, ep_len=3, with_masks=False, max_videos=None):
        self.frames = np.load(os.path.join(root, f'{split}_frames.npy'), mmap_mode='r')
        self.seg = np.load(os.path.join(root, f'{split}_seg.npy'), mmap_mode='r') if with_masks else None
        starts = np.load(os.path.join(root, f'{split}_starts.npy'))
        names_file = os.path.join(root, f'{split}_names.json')
        self.names = json.load(open(names_file)) if os.path.isfile(names_file) else None
        self.with_masks = with_masks
        self.ep_len = ep_len

        num_videos = len(starts) - 1
        if max_videos is not None:
            num_videos = min(num_videos, max_videos)
        self.index = []                                   # (video id, first frame of the clip)
        for v in range(num_videos):
            length = int(starts[v + 1] - starts[v])
            for c in range(length // ep_len):
                self.index.append((v, int(starts[v]) + c * ep_len))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        _, t = self.index[idx]
        frames = np.array(self.frames[t:t + self.ep_len])                     # T, H, W, 3
        video = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.  # T, 3, H, W
        if not self.with_masks:
            return video
        seg = torch.from_numpy(np.array(self.seg[t:t + self.ep_len], dtype=np.int64))  # T, H, W
        return video, seg


class ArrayWriter:
    """Appends frames / segmentations of one split and writes the arrays above."""

    def __init__(self, out_dir, split, size):
        self.out_dir, self.split, self.size = out_dir, split, size
        self.frames, self.segs, self.starts, self.names = [], [], [0], []

    def add(self, name, frames, segs):
        assert frames.shape[0] == segs.shape[0] and frames.shape[1:] == (self.size, self.size, 3)
        self.frames.append(frames.astype(np.uint8))
        self.segs.append(segs.astype(np.uint8))
        self.starts.append(self.starts[-1] + frames.shape[0])
        self.names.append(name)

    def close(self):
        os.makedirs(self.out_dir, exist_ok=True)
        p = lambda kind: os.path.join(self.out_dir, f'{self.split}_{kind}')
        np.save(p('frames.npy'), np.concatenate(self.frames))
        np.save(p('seg.npy'), np.concatenate(self.segs))
        np.save(p('starts.npy'), np.array(self.starts, dtype=np.int64))
        json.dump(self.names, open(p('names.json'), 'w'), indent=0)
        print(f'{self.split}: {len(self.names):,} videos, {self.starts[-1]:,} frames, '
              f'max instance id {max(int(s.max()) for s in self.segs)}', flush=True)
