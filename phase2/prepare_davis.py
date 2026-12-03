"""DAVIS 2017 (unsupervised, 480p) -> 64x64 arrays for STEVE.

Splits:
  train       the 60 videos of ImageSets/2017/train.txt
  test        the 30 videos of ImageSets/2017/val.txt (used as the test set:
              the DAVIS 2019 unsupervised test-dev release has no ground-truth
              masks, so FG-ARI / mBO cannot be computed on it)
  validation  6 of the training videos, only used to monitor the validation loss

Frames are resized from 854x480 to 64x64 (whole frame, bicubic, so no annotated
object is cropped away); `Annotations_unsupervised` instance masks are resized
with nearest neighbour.

    python prepare_davis.py --out data/davis_64
"""
import argparse
import os
import urllib.request
import zipfile

import numpy as np
from PIL import Image

from data import ArrayWriter

URL = 'https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-Unsupervised-trainval-480p.zip'


def load_video(root, name, size):
    img_dir = os.path.join(root, 'JPEGImages', '480p', name)
    ann_dir = os.path.join(root, 'Annotations_unsupervised', '480p', name)
    frames, segs = [], []
    for f in sorted(os.listdir(img_dir)):
        img = Image.open(os.path.join(img_dir, f)).convert('RGB').resize((size, size), Image.BICUBIC)
        ann = Image.open(os.path.join(ann_dir, f.replace('.jpg', '.png'))).resize((size, size), Image.NEAREST)
        seg = np.array(ann).astype(np.int64)
        seg[seg == 255] = 0                                  # void label (if any) -> background
        frames.append(np.array(img))
        segs.append(seg)
    return np.stack(frames), np.stack(segs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='data/davis_64')
    p.add_argument('--raw', default='data/davis_raw')
    p.add_argument('--size', type=int, default=64)
    p.add_argument('--num_val', type=int, default=6)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()

    root = os.path.join(a.raw, 'DAVIS')
    if not os.path.isdir(root):
        os.makedirs(a.raw, exist_ok=True)
        zpath = os.path.join(a.raw, 'davis.zip')
        print('downloading', URL, flush=True)
        urllib.request.urlretrieve(URL, zpath)
        zipfile.ZipFile(zpath).extractall(a.raw)
        os.remove(zpath)

    read = lambda s: [l.strip() for l in open(os.path.join(root, 'ImageSets', '2017', f'{s}.txt')) if l.strip()]
    train, test = read('train'), read('val')
    val = sorted(np.random.default_rng(a.seed).choice(train, a.num_val, replace=False).tolist())
    print(f'train {len(train)}  test (DAVIS val) {len(test)}  validation (from train) {val}', flush=True)

    for split, names in [('train', train), ('validation', val), ('test', test)]:
        w = ArrayWriter(a.out, split, a.size)
        for n in names:
            w.add(n, *load_video(root, n, a.size))
        w.close()


if __name__ == '__main__':
    main()
