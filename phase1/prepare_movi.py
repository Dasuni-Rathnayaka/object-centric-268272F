"""Download a MOVi split from the public Kubric bucket and store it at 64x64.

Based on `download_movi.py` / `download_movi_with_masks.py` from the STEVE
repository (evaluate branch), but instead of writing one PNG per frame (and
25 mask PNGs per frame) it writes two compact uint8 .npy arrays per split:

    <out>/<split>_video.npy  (N, 24, 64, 64, 3)
    <out>/<split>_seg.npy    (N, 24, 64, 64)    0 = background, 1..K = objects

Frames are resized 128 -> 64 with PIL (bicubic, as STEVE's data loader does)
and segmentations with nearest neighbour.

Example:
    python prepare_movi.py --level c --split train --out data/movi_c_64
"""
import argparse
import os
import time

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument('--level', default='c')
parser.add_argument('--split', default='train', choices=['train', 'validation', 'test'])
parser.add_argument('--version', default='1.0.0')
parser.add_argument('--source_size', type=int, default=128)
parser.add_argument('--image_size', type=int, default=64)
parser.add_argument('--max_videos', type=int, default=None)
parser.add_argument('--out', default='data/movi_c_64')
parser.add_argument('--data_dir', default='gs://kubric-public/tfds')
args = parser.parse_args()

import tensorflow as tf  # noqa: E402
import tensorflow_datasets as tfds  # noqa: E402

tf.config.set_visible_devices([], 'GPU')  # keep TF off the GPU

builder = tfds.builder(f'movi_{args.level}/{args.source_size}x{args.source_size}:{args.version}',
                       data_dir=args.data_dir)
num = builder.info.splits[args.split].num_examples
if args.max_videos:
    num = min(num, args.max_videos)

# Only decode what we need; skip flow / depth / normals / coordinates.
skip = {k: tfds.decode.SkipDecoding() for k in
        ['backward_flow', 'forward_flow', 'depth', 'normal', 'object_coordinates']}
ds = builder.as_dataset(split=f'{args.split}[:{num}]', decoders=skip, shuffle_files=False,
                        read_config=tfds.ReadConfig(interleave_cycle_length=16))
ds = ds.map(lambda r: {'video': r['video'], 'segmentations': r['segmentations']},
            num_parallel_calls=tf.data.AUTOTUNE).prefetch(8)

os.makedirs(args.out, exist_ok=True)
S = args.image_size
video_path = os.path.join(args.out, f'{args.split}_video.npy')
seg_path = os.path.join(args.out, f'{args.split}_seg.npy')
videos = segs = None

start = time.time()
for i, rec in enumerate(tfds.as_numpy(ds)):
    if i >= num:
        break
    vid, seg = rec['video'], rec['segmentations'][..., 0]
    T = vid.shape[0]
    if videos is None:
        videos = np.lib.format.open_memmap(video_path + '.tmp', mode='w+', dtype=np.uint8, shape=(num, T, S, S, 3))
        segs = np.lib.format.open_memmap(seg_path + '.tmp', mode='w+', dtype=np.uint8, shape=(num, T, S, S))
    for t in range(T):
        videos[i, t] = np.asarray(Image.fromarray(vid[t]).resize((S, S), Image.BICUBIC))
        segs[i, t] = np.asarray(Image.fromarray(seg[t]).resize((S, S), Image.NEAREST))
    if (i + 1) % 250 == 0 or i + 1 == num:
        el = time.time() - start
        print(f'{args.split}: {i + 1:,}/{num:,} videos  ({el / 60:.1f} min, ETA {el / (i + 1) * (num - i - 1) / 60:.1f} min)',
              flush=True)

videos.flush(); segs.flush()
del videos, segs
os.replace(video_path + '.tmp', video_path)
os.replace(seg_path + '.tmp', seg_path)
print('saved', video_path, seg_path)
