# Kaggle kernel (CPU + internet): download MOVi-C from the public Kubric bucket
# and store train / validation / test at 64x64 as .npy arrays in /kaggle/working.
# Input: the code dataset (this repository).
import glob
import os
import subprocess
import sys

code_dir = os.path.dirname(glob.glob('/kaggle/input/**/prepare_movi.py', recursive=True)[0])
out = '/kaggle/working/movi_c_64'
for split in ['validation', 'test', 'train']:
    subprocess.run([sys.executable, os.path.join(code_dir, 'prepare_movi.py'),
                    '--level', 'c', '--split', split, '--out', out], check=True)
subprocess.run(['ls', '-la', out])
