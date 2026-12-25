"""CO3D v2 -> 64x64 arrays for STEVE.

Index number 268272F is even, so the second 10 of the CO3D categories (in the
alphabetical order of the official category list) are used:
    bowl, broccoli, cake, car, carrot, cellphone, chair, couch, cup, donut

From each category 100 sequences ("instances") are drawn at random (seed 0)
from all sequences of that category; the first 80 go to `train`, the last 20
to `test`. 2 training sequences per category (20 in total) are also written to
`validation`, which is only used to monitor the validation loss.

The full categories are ~1 TB, so nothing is downloaded in bulk: the central
directory of every official zip part is read over HTTP and only the `images/`
and `masks/` files of the selected sequences are fetched with range requests.
Every `--stride`-th frame is kept; frames are centre-cropped to a square
(CO3D objects are centred), resized to 64x64, and the foreground mask
(probability >= 0.5) becomes instance id 1 (background 0).

    python prepare_co3d.py --out data/co3d_64
"""
import argparse
import io
import json
import struct
import time
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from data import ArrayWriter

LINKS = 'https://raw.githubusercontent.com/facebookresearch/co3d/main/co3d/links.json'


def http(url, start=None, end=None, tries=6):
    headers = {} if start is None else {'Range': f'bytes={start}-{end}'}
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers, method='GET')
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:                                  # network hiccup -> retry
            if i == tries - 1:
                raise
            print('retry', url, start, e, flush=True)
            time.sleep(2 ** i)


class RemoteFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (enough for zipfile)."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method='HEAD')
        self.size = int(urllib.request.urlopen(req, timeout=120).headers['Content-Length'])

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.size, self.pos + len(b)) - 1
        data = http(self.url, self.pos, end)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def list_sequences(category, urls):
    """{sequence: {'images': {frame: (url, ZipInfo)}, 'masks': {...}}} over all zip parts."""
    seqs = defaultdict(lambda: {'images': {}, 'masks': {}})
    for url in urls:
        z = zipfile.ZipFile(io.BufferedReader(RemoteFile(url), buffer_size=8 << 20))
        for info in z.infolist():
            p = info.filename.split('/')
            if len(p) == 4 and p[0] == category and p[2] in ('images', 'masks') and p[3]:
                seqs[p[1]][p[2]][p[3].rsplit('.', 1)[0]] = (url, info)
    return seqs


def fetch_members(entries):
    """Read several zip members of one part with a single range request."""
    url = entries[0][0]
    infos = [e[1] for e in entries]
    lo = min(i.header_offset for i in infos)
    hi = max(i.header_offset + 30 + len(i.orig_filename.encode()) + 1024 + i.compress_size for i in infos)
    buf = http(url, lo, hi)
    out = []
    for i in infos:
        h = i.header_offset - lo
        assert buf[h:h + 4] == b'PK\x03\x04', 'bad local header'
        n, e = struct.unpack('<HH', buf[h + 26:h + 30])
        raw = buf[h + 30 + n + e: h + 30 + n + e + i.compress_size]
        out.append(raw if i.compress_type == 0 else zlib.decompressobj(-15).decompress(raw))
    return out


def centre_crop(img):
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))


def load_sequence(seq, stride, size):
    frames = sorted(set(seq['images']) & set(seq['masks']))[::stride]
    imgs = fetch_members([seq['images'][f] for f in frames])
    msks = fetch_members([seq['masks'][f] for f in frames])
    rgb, seg = [], []
    for ib, mb in zip(imgs, msks):
        img = centre_crop(Image.open(io.BytesIO(ib)).convert('RGB'))
        msk = Image.open(io.BytesIO(mb)).convert('L')
        if msk.size != img.size:                                # masks share the image size; be safe
            msk = msk.resize(Image.open(io.BytesIO(ib)).size, Image.BILINEAR)
        msk = centre_crop(msk)
        rgb.append(np.array(img.resize((size, size), Image.BICUBIC)))
        seg.append((np.array(msk.resize((size, size), Image.BILINEAR)) >= 128).astype(np.uint8))
    return np.stack(rgb), np.stack(seg)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='data/co3d_64')
    p.add_argument('--index_parity', choices=['odd', 'even'], default='even')   # 268272F -> even
    p.add_argument('--per_category', type=int, default=100)
    p.add_argument('--num_train', type=int, default=80)
    p.add_argument('--val_per_category', type=int, default=2)
    p.add_argument('--stride', type=int, default=2)
    p.add_argument('--size', type=int, default=64)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=16)
    a = p.parse_args()

    links = json.loads(http(LINKS))['full']
    cats = sorted(c for c in links if c != 'METADATA')
    cats = cats[:10] if a.index_parity == 'odd' else cats[10:20]
    print('categories:', cats, flush=True)

    writers = {s: ArrayWriter(a.out, s, a.size) for s in ('train', 'validation', 'test')}
    chosen = {}
    for cat in cats:
        t0 = time.time()
        seqs = list_sequences(cat, links[cat])
        names = sorted(s for s in seqs if len(set(seqs[s]['images']) & set(seqs[s]['masks'])) >= 30)
        pick = np.random.default_rng(a.seed).choice(names, a.per_category, replace=False).tolist()
        chosen[cat] = pick
        with ThreadPoolExecutor(a.workers) as ex:
            data = list(ex.map(lambda s: load_sequence(seqs[s], a.stride, a.size), pick))
        for k, (s, (rgb, seg)) in enumerate(zip(pick, data)):
            name = f'{cat}/{s}'
            if k < a.num_train:
                writers['train'].add(name, rgb, seg)
                if k < a.val_per_category:
                    writers['validation'].add(name, rgb, seg)
            else:
                writers['test'].add(name, rgb, seg)
        print(f'{cat}: {len(names)} sequences available, picked {len(pick)}, '
              f'{sum(d[0].shape[0] for d in data):,} frames, {time.time() - t0:.0f}s', flush=True)

    for w in writers.values():
        w.close()
    json.dump(chosen, open(f'{a.out}/selected_sequences.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
