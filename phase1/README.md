# Phase 1: STEVE on MOVi-C (64×64)

Task 1 of the NN2 assignment. All commands below are run from this `phase1/` folder.

**Model.** [STEVE](https://sites.google.com/view/slot-transformer-for-videos)
(Singh, Wu & Ahn, NeurIPS 2022), official PyTorch code from
<https://github.com/singhgautam/steve> (commit `b8de3e6`). The model files in
`steve/` (`steve.py`, `dvae.py`, `transformer.py`, `utils.py`) are copied
**unchanged**. STEVE is unsupervised, uses no pre-trained encoder, and
initialises its slots randomly (unconditional) from a learned Gaussian.

**Dataset.** MOVi-C (Kubric), one of the datasets the STEVE repository provides a
downloader for. The 128×128 TFDS release is downsampled to 64×64.

| split | videos | frames/video | use |
|-------|-------:|-------------:|-----|
| train | 9,737 | 24 | training |
| validation | 250 | 24 | validation loss / model selection |
| test | 999 | 24 | **FG-ARI reported here** |

## Results

Test split of MOVi-C (999 videos → 3,996 clips of 6 frames, 64×64), single seed (0).

| model | training | steps | test FG-ARI ↑ |
|---|---|---:|---:|
| STEVE, 64×64, MOVi-C | 50 min on 1× T4 | 5,105 | **39.0** |

FG-ARI is ×100, averaged over clips, using the checkpoint with the lowest validation loss
(`best_model.pt`, saved at step 5,000; the last checkpoint `final_model.pt`, at step 5,105, scores 37.6). Raw outputs, the training log
and the run configuration are in `results/session1_1h/`.

For reference, the STEVE paper trains for 200k steps. Our models are trained much less
because of the compute budget (see below), so these numbers are lower than a fully trained STEVE would get.

## Training configuration

Original STEVE hyper-parameters (the `train.py` defaults of the official repository) with
the 64×64 input, except where marked in bold:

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
| training steps | 5,105 (50 min time limit; original 200k), 77,896 training clips → 1.6 epochs |
| hardware | Kaggle free tier, 1× NVIDIA Tesla T4 |

**Differences from the original setup (resource limits).** The only compute available was Kaggle's free tier: a T4 GPU
(STEVE at 64×64 runs at about 1.7 steps/s) and a weekly GPU quota of 6 h. As the
assignment allows, the **number of training iterations was reduced** (time-limited training instead of
200k steps). Because the original 30k-step learning-rate warm-up and Gumbel-temperature anneal can't
finish in such a short run, both were **shortened to 5k steps** (`--lr_warmup_steps 5000
--tau_steps 5000`). Architecture, losses, optimiser, learning rates, batch size, number of slots and all
other hyper-parameters are the original ones. The full dataset (all 9,737 training videos) was used.

## Evaluation protocol

Following STEVE's `eval_fgari_video.py` (`evaluate` branch of the official repo):

* each test video (24 frames) is cut into 4 clips of 6 frames;
* the slots are inferred with `model.encode`, and each pixel is assigned to
  the slot with the highest slot-attention weight;
* **FG-ARI** is the adjusted Rand index between the predicted and ground-truth
  segmentations over all foreground pixels of the clip (all 6 × 64 × 64 pixels, so a slot
  has to keep following the same object over time). Background pixels (id 0) are ignored.
  The score is ×100 and averaged over all 3,996 test clips.
* mBO (each ground-truth object matched to the predicted mask with the highest IoU) is
  also computed but isn't required for Phase 1.

`metrics.py` is a batched GPU version of STEVE's `ari.py`. `tests/test_metrics.py` checks
that both give the same values.

## Folder layout

```
steve/                 official STEVE model code (unchanged) + its MIT licence
prepare_movi.py        MOVi download (TFDS, gs://kubric-public) -> 64x64 uint8 .npy arrays
data.py                clip dataset over those arrays
train.py               STEVE training (official loop + resume / time budget / auto device)
eval.py                FG-ARI and mBO on the test split + sample segmentation grid
metrics.py             FG-ARI / mBO
tests/test_metrics.py  checks FG-ARI against STEVE's reference implementation
kaggle/                Kaggle kernels used to produce the results
results/               logs, metrics and sample images from the reported run
```

## How to reproduce

### Locally (any CUDA GPU)

```bash
pip install torch torchvision numpy pillow scipy tensorflow tensorflow-datasets

# 1. data (about 10 min, ~4.2 GB on disk)
for s in train validation test; do
  python prepare_movi.py --level c --split $s --out data/movi_c_64
done

# 2. train (resumes automatically from runs/movi_c/checkpoint.pt)
python train.py --data_path data/movi_c_64 --out_dir runs/movi_c \
                --lr_warmup_steps 5000 --tau_steps 5000 --max_minutes 50

# 3. evaluate on the test split
python eval.py --model runs/movi_c/best_model.pt --data_path data/movi_c_64 \
               --split test --out runs/movi_c/test.json

# metric unit test
python tests/test_metrics.py
```

### On Kaggle (how the reported numbers were produced)

1. Upload the contents of `phase1/` as a private dataset `nn2-steve-code` (everything except `kaggle/`).
2. `kaggle kernels push -p kaggle/prep_data`: a CPU kernel with internet that writes the
   64×64 arrays.
3. `kaggle kernels push -p kaggle/train`: a T4 kernel that trains for `STEVE_MAX_MIN` minutes, saves
   `checkpoint.pt`, and evaluates `best_model.pt` / `final_model.pt` on the test split.
4. To continue training in a new session, download `checkpoint.pt` from the kernel output,
   upload it as a dataset version (e.g. `nn2-steve-ckpt`), add that dataset to
   `kaggle/train/kernel-metadata.json` and push again. The kernel resumes from the
   attached checkpoint, including optimiser state and step counter.

## References

* G. Singh, Y.-F. Wu, S. Ahn. *Simple Unsupervised Object-Centric Learning for Complex and
  Naturalistic Videos.* NeurIPS 2022.
* K. Greff et al. *Kubric: A scalable dataset generator.* CVPR 2022 (MOVi datasets).
