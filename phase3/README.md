# Phase 3: STEVE on CO3D (Task 2.b) and developmental visual diets (Task 3)

All commands below are run from this `phase3/` folder. The model, training loop and
evaluation are the Phase 2 ones (official [STEVE](https://github.com/singhgautam/steve)
code in `steve/`, unchanged, 64×64 input, trained from scratch, no pre-trained encoder).
What is new here:

* **Task 2.b**: STEVE trained and tested on CO3D (`prepare_co3d.py`).
* **Task 3**: a developmental "visual diet" on the input videos of both datasets
  (`visual_diet.py`, following Jinsi et al., 2023 and Cai et al., 2026):
  * **3.a blur**: every frame is blurred with a Gaussian of σ = 2 px (at 64×64);
  * **3.b blur + greyscale**: the blurred frames are converted to greyscale (luminance,
    repeated over the 3 channels so the architecture is unchanged);
  * **3.c curriculum**: a trained degraded model is fine-tuned while the blur is
    reduced and colour is restored step by step, until it sees the original videos.

The diet is applied on the GPU to every clip, both as the model input and as the
reconstruction target, so a model is trained **and tested** on the degraded videos
(3.a, 3.b). A 3.c model ends on the original videos, so it is tested on them.

![visual diet](results/visual_diet.png)

*Each row is one test frame (2 from DAVIS, then 2 from CO3D). The columns are: original,
3.a blur, 3.b blur + greyscale, then the 5 curriculum stages of 3.c (from the blurred
greyscale model).*

## Datasets

**DAVIS 2017** is the same as in Phase 2: 60 training videos, 6 of them also used for
validation, and the 30 videos of DAVIS 2017 val as the test set. The DAVIS 2019 test-dev
release has no ground-truth masks.

**CO3D v2.** Index number 268272F is even, so the **second 10** of the 50 categories
(alphabetical order of the official list) are used: bowl, broccoli, cake, car, carrot,
cellphone, chair, couch, cup, donut. From each category **100 sequences** are drawn at
random (seed 0). The **first 80 go to training and the last 20 to testing**, and 2 of the
training sequences per category are also used as the validation split (only for the
validation loss). The full categories are about 1 TB, so `prepare_co3d.py` reads only
the `images/` and `masks/` files of the selected sequences from the official zip files,
using HTTP range requests. Every 2nd frame is kept, centre-cropped to a square, and
resized to 64×64. The foreground mask (probability ≥ 0.5) is the single ground-truth
object (id 1). The chosen sequences are listed in `selected_sequences.json` in the data
folder.

| split | DAVIS 2017 | CO3D (10 categories) |
|-------|-----------:|---------------------:|
| train | 60 videos, 4,209 frames | 800 videos, 78,820 frames |
| validation (from train) | 6 videos, 427 frames | 20 videos, 1,896 frames |
| test | 30 videos, 1,999 frames → 323 clips | 200 videos, 19,661 frames → 3,128 clips |

## Results

Test split, clips of 6 frames, single seed (0). Scores are ×100 and averaged over clips.
For the runs trained from scratch, the checkpoint with the lowest validation loss
(`best_model.pt`) is reported. For the curriculum runs the validation loss changes with
the diet, so the last checkpoint (`final_model.pt`) is reported. All `test_*.json` files,
training logs and configurations are in `results/<dataset>_<run>/`.

### DAVIS 2017

| task | model | test input | steps | FG-ARI ↑ | mBO ↑ |
|---|---|---|---:|---:|---:|
| 2.a | original videos (Phase 2) | original | 10,000 | 9.0 | 24.2 |
| 3.a | blur | blurred | 10,000 | 9.1 | 25.3 |
| 3.b | blur + greyscale | blurred, grey | 10,000 | **9.9** | 24.9 |
| 3.c | 3.a model + curriculum (blur → sharp) | original | 10,000 + 5,000 | 9.1 | **25.5** |
| 3.c | 3.b model + curriculum (blur → sharp, grey → colour) | original | 10,000 + 5,000 | 9.0 | 22.6 |

### CO3D

| task | model | test input | steps | FG-ARI ↑ | mBO ↑ |
|---|---|---|---:|---:|---:|
| 2.b | original videos | original | 10,000 | 0.1 | 34.4 |
| 3.a | blur | blurred | 10,000 | 0.1 | **34.9** |
| 3.b | blur + greyscale | blurred, grey | 10,000 | 0.1 | 31.7 |
| 3.c | 3.a model + curriculum (blur → sharp) | original | 10,000 + 5,000 | 0.2 | 34.7 |
| 3.c | 3.b model + curriculum (blur → sharp, grey → colour) | original | 10,000 + 5,000 | 0.0 | 29.0 |

The last checkpoints of the runs trained from scratch score within 0.2 of the numbers
above (see `test_final_model.json`). 6 of the 3,128 CO3D test clips have an empty
foreground mask and are left out of the averages.

**FG-ARI on CO3D.** Every CO3D frame has a single annotated object. With one ground-truth
segment, the adjusted Rand index over the foreground pixels is 1 only when all of them
fall into the same slot, and 0 otherwise (the agreement expected by chance is then
exactly the observed agreement). So CO3D FG-ARI is the fraction of clips in which one slot
covers the whole object in all 6 frames. That almost never happens here, because STEVE
splits each object over several slots (see the samples). **mBO is the informative metric
for CO3D.**

### Sample segmentations

Each figure shows 8 test clips. Each clip has three rows: the input frames (after the
diet), the ground-truth objects, and the STEVE slot assignment (each pixel coloured by
the slot with the highest attention weight). Every run folder also has
`test_*_slots.png` with the per-slot attention maps.

| | DAVIS 2017 | CO3D |
|---|---|---|
| original videos | [phase2](../phase2/results/davis_10k/test_best_model_samples.png) | [co3d_base](results/co3d_base/test_best_model_samples.png) |
| 3.a blur | [davis_blur](results/davis_blur/test_best_model_samples.png) | [co3d_blur](results/co3d_blur/test_best_model_samples.png) |
| 3.b blur + greyscale | [davis_grey_blur](results/davis_grey_blur/test_best_model_samples.png) | [co3d_grey_blur](results/co3d_grey_blur/test_best_model_samples.png) |
| 3.c from 3.a | [davis_curriculum_from_blur](results/davis_curriculum_from_blur/test_final_model_samples.png) | [co3d_curriculum_from_blur](results/co3d_curriculum_from_blur/test_final_model_samples.png) |
| 3.c from 3.b | [davis_curriculum_from_grey_blur](results/davis_curriculum_from_grey_blur/test_final_model_samples.png) | [co3d_curriculum_from_grey_blur](results/co3d_curriculum_from_grey_blur/test_final_model_samples.png) |

CO3D, original videos (Task 2.b):

![CO3D samples](results/co3d_base/test_best_model_samples.png)

DAVIS, blur + greyscale (Task 3.b):

![DAVIS grey blur samples](results/davis_grey_blur/test_best_model_samples.png)

CO3D, curriculum from the blurred model (Task 3.c), tested on the original videos:

![CO3D curriculum samples](results/co3d_curriculum_from_blur/test_final_model_samples.png)

### Discussion

* **CO3D vs. DAVIS.** CO3D has many more training videos (800 vs. 60) and one large,
  centred object per frame, so mBO is higher than on DAVIS (34.4 vs. 24.2). The slots
  still follow colour and texture regions rather than objects: the object is usually
  split into 2–4 slots and the rest of the frame (table, floor) is shared by the
  remaining slots. That gives mBO around 35 and FG-ARI near 0.
* **Blur (3.a)** does not hurt and slightly helps on both datasets (DAVIS mBO 24.2 → 25.3,
  CO3D 34.4 → 34.9). Blur removes fine texture, so the slots become smoother and larger
  blobs that line up a little better with object extent. The differences are small,
  about 1 point, with a single seed.
* **Blur + greyscale (3.b)** gives the best DAVIS FG-ARI (9.9) but lower CO3D mBO (31.7).
  Without colour, many CO3D objects (e.g. a carrot on brown tiles, a wooden chair on a
  wooden floor) differ from the background mainly in hue, so they are harder to separate.
* **Curriculum (3.c).** Fine-tuning the blurred model while the blur is removed gives a
  model that works on the original videos at least as well as training on them from the
  start (DAVIS mBO 25.5 vs. 24.2, CO3D 34.7 vs. 34.4). It has had 5k more steps, so part
  of this gain may come from the longer training. Starting from the blurred greyscale
  model is worse on both datasets (DAVIS 22.6, CO3D 29.0). Re-introducing colour changes
  the input statistics a lot, and 5k steps (1k per stage) are not enough for the model
  to adapt. The final stage on full colour is only 1k steps.
* Overall, the early low-acuity input (blur) is the useful part of the visual diet for
  STEVE at 64×64. Early greyscale input does not help this model within this training
  budget.

**About Task 3.c.** The assignment asks to fine-tune "the model in 3.a by gradually
reducing the blur and restoring color". The 3.a model is trained on blurred colour
videos, so colour can only be restored when starting from the blurred greyscale model of
3.b. Both versions were run: from 3.a (blur → sharp) and from 3.b (blur → sharp and
grey → colour).

## Training configuration

Everything is the Phase 1/2 configuration (STEVE defaults at 64×64); only the number of
iterations is reduced.

| hyper-parameter | value |
|---|---|
| input size | 64 × 64, clips of 3 frames (`ep_len=3`) |
| batch size | 24 clips |
| slots / slot size / iterations | 15 / 192 / 2 |
| CNN encoder | 4 conv layers, 64 channels, stride 1 |
| dVAE vocabulary | 4096 tokens, 16×16 token grid |
| transformer decoder | 8 blocks, 4 heads, d_model 192, dropout 0.1 |
| predictor | 1 transformer block, 4 heads |
| optimiser | Adam; lr dVAE 3e-4, encoder 1e-4, decoder 3e-4, gradient clipping 0.05 (∞-norm) |
| training from scratch (2.b, 3.a, 3.b) | **10,000 steps** (original 200k); lr warm-up and Gumbel-τ anneal 1.0 → 0.1 over 5k steps (original 30k); lr half-life 250k |
| curriculum fine-tuning (3.c) | **5,000 steps**: 5 stages × 1,000 steps, blur σ 2 → 1.5 → 1 → 0.5 → 0, saturation 0 → 0.25 → 0.5 → 0.75 → 1 (3.b start) or 1 (3.a start); new optimiser, no lr warm-up, τ = 0.1 |
| visual diet | Gaussian blur σ = 2 px (kernel radius ⌈3σ⌉, reflect padding); greyscale = 0.299 R + 0.587 G + 0.114 B |
| hardware | Kaggle, 1 × NVIDIA Tesla T4, about 1.9 steps/s (about 90 min per 10k-step run) |

10,000 steps matches the DAVIS model of Phase 2, so all DAVIS results above use the same
training length. On CO3D, 10,000 steps is about 9 passes over the 26,000 training clips.
The DAVIS Phase 2 model was trained on an Apple M4 Pro with the same configuration.

## How to reproduce

Works on a CUDA GPU or Apple Silicon (MPS).

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision numpy scipy pillow

# 1. data (DAVIS: ~800 MB download; CO3D: ~1.6 GB of 64x64 arrays, fetched with range requests)
python prepare_davis.py --out data/davis_64 --raw data/davis_raw
python prepare_co3d.py  --out data/co3d_64

# 2. train (example for CO3D; use --data_path data/davis_64 for DAVIS)
COMMON="--steps 10000 --lr_warmup_steps 5000 --tau_steps 5000 --val_every 2500"
python train.py --data_path data/co3d_64 --out_dir runs/co3d_base      $COMMON                                  # 2.b
python train.py --data_path data/co3d_64 --out_dir runs/co3d_blur      $COMMON --blur_sigma 2                   # 3.a
python train.py --data_path data/co3d_64 --out_dir runs/co3d_grey_blur $COMMON --blur_sigma 2 --saturation 0    # 3.b

FT="--steps 5000 --curriculum_stages 5 --lr_warmup_steps 0 --tau_start 0.1 --val_every 1000"
python train.py --data_path data/co3d_64 --out_dir runs/co3d_curriculum_from_blur $FT \
                --init runs/co3d_blur/best_model.pt --blur_sigma 2                                              # 3.c
python train.py --data_path data/co3d_64 --out_dir runs/co3d_curriculum_from_grey_blur $FT \
                --init runs/co3d_grey_blur/best_model.pt --blur_sigma 2 --saturation 0                          # 3.c

# 3. evaluate on the test split (the diet is read from the run's args.json; curriculum runs
#    are tested on the original videos). Writes the JSON, the samples image and the slot maps.
python eval.py --model runs/co3d_blur/best_model.pt --data_path data/co3d_64 --split test \
               --out runs/co3d_blur/test_best_model.json

# figure of the visual diet, and unit tests
python show_diet.py --davis data/davis_64 --co3d data/co3d_64 --out results/visual_diet.png
python tests/test_metrics.py && python tests/test_visual_diet.py
```

`kaggle/davis/run_kernel.py` and `kaggle/co3d/run_kernel.py` are the Kaggle scripts that
produced the results: they run the commands above one after the other for one dataset
(the DAVIS script skips the original-video run, which is Phase 2).

## Folder layout

```
steve/                  official STEVE model code (unchanged) + its MIT licence
prepare_davis.py        DAVIS 2017 -> 64x64 arrays (as in Phase 2)
prepare_co3d.py         CO3D v2, 10 categories x 100 sequences -> 64x64 arrays (train / validation / test)
data.py                 clip dataset over videos of different lengths
visual_diet.py          Gaussian blur, greyscale and the curriculum schedule
train.py                STEVE training + visual diet, fine-tuning (--init) and curriculum
eval.py                 FG-ARI and mBO on the test split + sample segmentations
metrics.py              FG-ARI / mBO
show_diet.py            the visual diet figure
tests/                  FG-ARI vs. STEVE's reference implementation; visual diet vs. torchvision
kaggle/                 Kaggle scripts (one GPU session per dataset)
results/                metrics, sample images, training logs and configurations of every run
```

## References

* G. Singh, Y.-F. Wu, S. Ahn. *Simple Unsupervised Object-Centric Learning for Complex and
  Naturalistic Videos.* NeurIPS 2022.
* J. Reizenstein et al. *Common Objects in 3D: Large-Scale Learning and Evaluation of
  Real-life 3D Category Reconstruction.* ICCV 2021.
* O. Jinsi, M. M. Henderson, M. J. Tarr. *Early experience with low-pass filtered images
  facilitates visual category learning in a neural network model.* PLOS ONE 18(1), 2023.
* Y. Cai, Q. Lin, B. S. Nunna, M. Zhang. *Learning to See Through a Baby's Eyes: Early
  Visual Diets Enable Robust Visual Intelligence in Humans and Machines.* CVPR 2026.
* J. Pont-Tuset et al. *The 2017 DAVIS Challenge on Video Object Segmentation.* arXiv:1704.00675, 2017.
