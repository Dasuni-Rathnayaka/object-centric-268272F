# Kaggle kernel (GPU, T4): all Phase 3 runs for one dataset, one after the other,
# each followed by the test-set evaluation. Inputs: the Phase 3 code dataset and
# the data-prep kernel output (64x64 DAVIS 2017 / CO3D arrays).
import glob
import os
import subprocess
import sys

DATASET = 'co3d_64'
RUNS = ['base', 'blur', 'grey_blur', 'curriculum_from_blur', 'curriculum_from_grey_blur']

SIGMA = '2.0'                                         # blur std (pixels at 64x64)
# As in Phases 1-2: 10k steps, 5k-step lr warm-up / Gumbel-tau anneal, rest = STEVE defaults.
SCRATCH = ['--steps', '10000', '--lr_warmup_steps', '5000', '--tau_steps', '5000', '--val_every', '2500',
           '--max_minutes', '120']
# Fine-tuning: 5 stages x 1k steps, no warm-up, tau already annealed.
FINETUNE = ['--steps', '5000', '--curriculum_stages', '5', '--lr_warmup_steps', '0', '--tau_start', '0.1',
            '--val_every', '1000', '--max_minutes', '60']
ARGS = {
    'base': SCRATCH,
    'blur': SCRATCH + ['--blur_sigma', SIGMA],
    'grey_blur': SCRATCH + ['--blur_sigma', SIGMA, '--saturation', '0'],
    'curriculum_from_blur': FINETUNE + ['--init', 'blur/best_model.pt', '--blur_sigma', SIGMA],
    'curriculum_from_grey_blur': FINETUNE + ['--init', 'grey_blur/best_model.pt', '--blur_sigma', SIGMA,
                                             '--saturation', '0'],
}

code_dir = os.path.dirname(glob.glob('/kaggle/input/**/visual_diet.py', recursive=True)[0])
data_dir = os.path.dirname([p for p in glob.glob('/kaggle/input/**/train_frames.npy', recursive=True)
                            if os.sep + DATASET + os.sep in p][0])
work = '/kaggle/working'
subprocess.run(['nvidia-smi'])

for name in RUNS:
    out = os.path.join(work, name)
    args = [a if not a.endswith('_model.pt') else os.path.join(work, a) for a in ARGS[name]]
    print(f'===== {name}: {" ".join(args)}', flush=True)
    r = subprocess.run([sys.executable, os.path.join(code_dir, 'train.py'), '--data_path', data_dir,
                        '--out_dir', out, '--ckpt_every_min', '20'] + args)
    if r.returncode != 0:
        print(f'===== {name} failed ({r.returncode})', flush=True)
        continue
    models = ['final_model.pt'] if name.startswith('curriculum') else ['best_model.pt', 'final_model.pt']
    for m in models:
        subprocess.run([sys.executable, os.path.join(code_dir, 'eval.py'), '--model', os.path.join(out, m),
                        '--data_path', data_dir, '--split', 'test', '--num_workers', '2',
                        '--out', os.path.join(out, f'test_{m[:-3]}.json')])
    ckpt = os.path.join(out, 'checkpoint.pt')
    if os.path.exists(ckpt):
        os.remove(ckpt)                               # keep best / final weights only
