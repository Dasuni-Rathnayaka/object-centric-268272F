# Kaggle kernel (GPU): train STEVE on MOVi-C 64x64, resuming from the latest
# checkpoint if one is attached, then evaluate FG-ARI / mBO on the test split.
# Inputs: code dataset, prepared-data kernel output, optional checkpoint dataset.
import glob
import os
import shutil
import subprocess
import sys

STEPS = int(os.environ.get('STEVE_STEPS', 200000))      # upper bound on optimiser steps
MAX_MINUTES = float(os.environ.get('STEVE_MAX_MIN', 50))   # 1 h budget: 50 min training + test eval
# The original 30k-step lr warm-up / Gumbel-tau anneal would not finish within the
# 1 h budget, so both are shortened to 5k steps (everything else as in STEVE).
EXTRA = ['--lr_warmup_steps', '5000', '--tau_steps', '5000', '--val_every', '2500', '--ckpt_every_min', '15']

code_dir = os.path.dirname(glob.glob('/kaggle/input/**/train.py', recursive=True)[0])
data_dir = os.path.dirname(glob.glob('/kaggle/input/**/train_video.npy', recursive=True)[0])
run_dir = '/kaggle/working/run'
os.makedirs(run_dir, exist_ok=True)

prev = glob.glob('/kaggle/input/**/checkpoint.pt', recursive=True)
if prev:
    shutil.copy(prev[0], os.path.join(run_dir, 'checkpoint.pt'))
    best = os.path.join(os.path.dirname(prev[0]), 'best_model.pt')
    if os.path.isfile(best):
        shutil.copy(best, os.path.join(run_dir, 'best_model.pt'))
    for f in glob.glob(os.path.join(os.path.dirname(prev[0]), 'log.jsonl')):
        shutil.copy(f, os.path.join(run_dir, 'log.jsonl'))
    print('resuming from', prev[0], flush=True)

subprocess.run(['nvidia-smi'])
subprocess.run([sys.executable, os.path.join(code_dir, 'train.py'),
                '--data_path', data_dir, '--out_dir', run_dir,
                '--steps', str(STEPS), '--max_minutes', str(MAX_MINUTES)] + EXTRA, check=True)

for name in ['best_model.pt', 'final_model.pt']:
    subprocess.run([sys.executable, os.path.join(code_dir, 'eval.py'),
                    '--model', os.path.join(run_dir, name), '--data_path', data_dir,
                    '--split', 'test', '--out', os.path.join(run_dir, f'test_{name[:-3]}.json')], check=True)
