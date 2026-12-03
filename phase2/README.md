# Phase 2: STEVE on DAVIS 2017 (64×64)

Task 2.a of the NN2 assignment. All commands below are run from this `phase2/` folder.

**Model.** The same [STEVE](https://sites.google.com/view/slot-transformer-for-videos)
setup as Phase 1 (official code from <https://github.com/singhgautam/steve>, model
files in `steve/` copied unchanged). It is unsupervised, uses no pre-trained encoder,
and its slots are initialised randomly. The model is **trained from scratch on DAVIS**;
nothing from the Phase 1 MOVi-C model is reused.

**Dataset.** DAVIS 2017, unsupervised track, 480p
(`DAVIS-2017-Unsupervised-trainval-480p.zip`). Ground truth is the
`Annotations_unsupervised` instance masks. Whole frames are resized from 854×480 to
64×64 (bicubic), so no annotated object is cropped away, and masks are resized with
nearest neighbour.

The DAVIS 2019 unsupervised test-dev release has no public ground-truth masks, so
FG-ARI and mBO can't be computed on it. The 30 videos of the official DAVIS 2017
**val** split are used as the test set instead, and are never seen during training
or model selection.

| split | videos | frames | use |
|-------|-------:|-------:|-----|
| train | 60 (DAVIS 2017 train) | 4,209 | training |
| validation | 6 (taken from train, seed 0) | 427 | validation loss / model selection |
| test | 30 (DAVIS 2017 val) | 1,999 | **FG-ARI and mBO reported here** |

The validation videos (boat, dog-gooses, drone, longboard, motorbike, skate-park) are
also part of the training set. They are only used to pick the checkpoint, never for the
reported numbers.

## Results

Test split (30 videos → 323 clips of 6 frames, 64×64), single seed (0).

| model | training | steps | test FG-ARI ↑ | test mBO ↑ |
|---|---|---:|---:|---:|
| STEVE, 64×64, DAVIS 2017 | 150 min on Apple M4 Pro | 10,000 | **9.0** | **24.2** |

Both scores are ×100 and averaged over clips. They come from the checkpoint with the
lowest validation loss (`best_model.pt`, step 10,000). The last checkpoint
(`final_model.pt`, step 10,391) scores FG-ARI 8.9 and mBO 24.9. Raw outputs, the
training log and the run configuration are in `results/davis_10k/`.

### Sample segmentations

![DAVIS test samples](results/davis_10k/test_best_model_samples.png)

Eight test clips spread evenly over the test set. Each clip has three rows: the input
frames, the ground-truth instances, and the STEVE slot assignment (each pixel coloured by
the slot with the highest attention weight). `test_best_model_slots.png` shows the
per-slot attention maps for the same model.

### Discussion

DAVIS is much harder for STEVE than MOVi-C (Phase 1 test FG-ARI 39.0):

* **Little data.** 60 real videos (4,209 frames) against 9,737 synthetic MOVi-C videos.
  Training passes over the data about 180 times, and the validation loss is still falling
  at the end of training.
* **Cluttered real backgrounds.** STEVE divides the whole frame among its 15 slots, so
  most slots end up on background regions (ground, sky, crowds). The DAVIS foreground is
  only 1–4 annotated objects, often small or thin (bikes, people far away).
* **64×64 input.** At this resolution many DAVIS objects are only a few pixels wide.

In the samples, the slots split each frame into regions whose boundaries follow colour
and texture more than object extent. A large object is usually split over several slots,
and small objects are merged into a background slot. That is why mBO
(best overlap per ground-truth object) is higher than FG-ARI (which penalises one object
being split over many slots).

## Training configuration

The Phase 1 configuration, unchanged:

| hyper-parameter | value |
|---|---|
| input size | 64 × 64, clips of 3 frames (`ep_len=3`) |
| batch size | 24 clips |
| slots / slot size / iterations | 15 / 192 / 2 |
| CNN encoder | 4 conv layers, 64 channels, stride 1 (64×64 feature map) |
| dVAE vocabulary | 4096 tokens, 16×16 token grid (downsample 4) |
| transformer decoder | 8 blocks, 4 heads, d_model 192, dropout 0.1 |
| predictor | 1 transformer block, 4 heads |
| optimiser | Adam; lr dVAE 3e-4, encoder 1e-4, decoder 3e-4 |
| lr schedule | linear warm-up **5k** steps (original 30k), exponential decay half-life 250k steps |
| Gumbel temperature | cosine anneal 1.0 → 0.1 over **5k** steps (original 30k) |
| gradient clipping | 0.05 (∞-norm) |
| training steps | 10,391 (150 min time limit; original 200k), 1,380 training clips → about 180 epochs |
| hardware | Apple M4 Pro, 24 GB (PyTorch 2.15, MPS backend), about 1.15 steps/s |

As in Phase 1, the only change from the original STEVE setup is the **number of
training iterations** (time-limited training instead of 200k steps). Because of that
the warm-up and temperature anneal are shortened to 5k steps. The full `args.json` is in
`results/davis_10k/`.

## Evaluation protocol

The same as Phase 1 (following STEVE's `eval_fgari_video.py`):

* each test video is cut into non-overlapping clips of 6 frames (leftover frames at the
  end of a video are dropped), giving 323 clips;
* the slots are inferred with `model.encode`, and each pixel is assigned to the slot
  with the highest slot-attention weight;
* **FG-ARI** is the adjusted Rand index between predicted and ground-truth segmentations
  over all foreground pixels of the clip (all 6 × 64 × 64 pixels, so a slot has to keep
  following the same object over time). Background (id 0) is ignored;
* **mBO** matches each ground-truth object in the clip to the predicted slot mask with the
  highest IoU and averages these IoUs over objects, then over clips.

`tests/test_metrics.py` checks `metrics.py` against STEVE's reference `ari.py`.

## Folder layout

```
steve/                 official STEVE model code (unchanged) + its MIT licence
prepare_davis.py       DAVIS 2017 download -> 64x64 uint8 .npy arrays (train / validation / test)
data.py                clip dataset over videos of different lengths
train.py               STEVE training (official loop + resume / time budget / auto device)
eval.py                FG-ARI and mBO on the test split + sample segmentation grid
metrics.py             FG-ARI / mBO
tests/test_metrics.py  checks FG-ARI against STEVE's reference implementation
results/davis_10k/     metrics, sample images, training log and configuration of the reported run
```

## How to reproduce

Works on a CUDA GPU or Apple Silicon (MPS); about 10 GB of memory is used during
training.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision numpy scipy pillow

# 1. data (downloads about 800 MB; ~2.2 GB on disk with the 64x64 arrays)
python prepare_davis.py --out data/davis_64 --raw data/davis_raw

# 2. train for 150 min (resumes automatically from runs/davis/checkpoint.pt)
python train.py --data_path data/davis_64 --out_dir runs/davis --max_minutes 150 \
                --lr_warmup_steps 5000 --tau_steps 5000 --val_every 2500 --ckpt_every_min 15

# 3. evaluate on the test split (writes the JSON, the samples image and the slot maps)
python eval.py --model runs/davis/best_model.pt --data_path data/davis_64 \
               --split test --out runs/davis/test_best_model.json

# metric unit test
python tests/test_metrics.py
```

## References

* G. Singh, Y.-F. Wu, S. Ahn. *Simple Unsupervised Object-Centric Learning for Complex and
  Naturalistic Videos.* NeurIPS 2022.
* J. Pont-Tuset et al. *The 2017 DAVIS Challenge on Video Object Segmentation.* arXiv:1704.00675, 2017.
* S. Caelles et al. *The 2019 DAVIS Challenge on VOS: Unsupervised Multi-Object Segmentation.* arXiv:1905.00737, 2019.
