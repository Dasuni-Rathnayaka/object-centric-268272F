"""Train STEVE (Singh et al., NeurIPS 2022) on DAVIS 2017 / CO3D, optionally with a
developmental visual diet (Task 3).

This is the official STEVE `train.py` with the same model, losses, optimiser,
learning-rate / temperature schedules and defaults. Changes:
  * data comes from `prepare_davis.py` / `prepare_co3d.py` arrays (see `data.py`)
  * `--blur_sigma` / `--saturation` degrade every clip (input and target) with
    `visual_diet.apply_diet` (Task 3.a: blur, Task 3.b: blur + greyscale)
  * `--init` starts from the weights of a trained model with a new optimiser, and
    `--curriculum_stages` reduces the blur and restores colour in stages during
    this fine-tuning (Task 3.c)
  * device is auto-detected (cuda / mps / cpu); DataParallel only if >1 GPU
  * resumable: a single checkpoint (model + optimiser + global step) is
    written every `--ckpt_every_min` minutes and before `--max_minutes`
    is reached, and training stops after `--steps` optimiser steps
  * TensorBoard video logging (moviepy) replaced by PNG grids
"""
import argparse
import json
import math
import os
import sys
import time

import torch
import torchvision.utils as vutils
from torch.nn import DataParallel as DP
from torch.nn.utils import clip_grad_norm_
from torch.optim import Adam
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'steve'))
from steve import STEVE  # noqa: E402
from utils import cosine_anneal, linear_warmup  # noqa: E402

from data import VideoClips  # noqa: E402
from visual_diet import Curriculum, apply_diet  # noqa: E402


def get_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=24)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--image_size', type=int, default=64)
    parser.add_argument('--img_channels', type=int, default=3)
    parser.add_argument('--ep_len', type=int, default=3)

    parser.add_argument('--data_path', default='data/davis_64')
    parser.add_argument('--max_train_videos', type=int, default=None)
    parser.add_argument('--out_dir', default='runs/davis')
    parser.add_argument('--resume', default=None, help='checkpoint to resume from (defaults to <out_dir>/checkpoint.pt)')
    parser.add_argument('--init', default=None, help='weights (best_model.pt / final_model.pt) to fine-tune from')

    parser.add_argument('--blur_sigma', type=float, default=0.0, help='Gaussian blur std in pixels (0 = none)')
    parser.add_argument('--saturation', type=float, default=1.0, help='1 = colour, 0 = greyscale')
    parser.add_argument('--curriculum_stages', type=int, default=0,
                        help='>0: blur goes from --blur_sigma to 0 and saturation from --saturation to 1 '
                             'in this many equal stages over --steps')

    parser.add_argument('--lr_dvae', type=float, default=3e-4)
    parser.add_argument('--lr_enc', type=float, default=1e-4)
    parser.add_argument('--lr_dec', type=float, default=3e-4)
    parser.add_argument('--lr_warmup_steps', type=int, default=30000)
    parser.add_argument('--lr_half_life', type=int, default=250000)
    parser.add_argument('--clip', type=float, default=0.05)
    parser.add_argument('--steps', type=int, default=200000)

    parser.add_argument('--num_iterations', type=int, default=2)
    parser.add_argument('--num_slots', type=int, default=15)
    parser.add_argument('--cnn_hidden_size', type=int, default=64)
    parser.add_argument('--slot_size', type=int, default=192)
    parser.add_argument('--mlp_hidden_size', type=int, default=192)
    parser.add_argument('--num_predictor_blocks', type=int, default=1)
    parser.add_argument('--num_predictor_heads', type=int, default=4)
    parser.add_argument('--predictor_dropout', type=float, default=0.0)

    parser.add_argument('--vocab_size', type=int, default=4096)
    parser.add_argument('--num_decoder_blocks', type=int, default=8)
    parser.add_argument('--num_decoder_heads', type=int, default=4)
    parser.add_argument('--d_model', type=int, default=192)
    parser.add_argument('--dropout', type=float, default=0.1)

    parser.add_argument('--tau_start', type=float, default=1.0)
    parser.add_argument('--tau_final', type=float, default=0.1)
    parser.add_argument('--tau_steps', type=int, default=30000)
    parser.add_argument('--hard', action='store_true')

    parser.add_argument('--log_every', type=int, default=500)
    parser.add_argument('--val_every', type=int, default=5000)
    parser.add_argument('--val_batches', type=int, default=100)
    parser.add_argument('--ckpt_every_min', type=float, default=30)
    parser.add_argument('--max_minutes', type=float, default=None, help='stop (after saving) once this wall time is used')
    return parser.parse_args(argv)


def pick_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def main():
    args = get_args()
    t_start = time.time()
    torch.manual_seed(args.seed)
    device = pick_device()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)
    print('device:', device, torch.cuda.get_device_name(0) if device.type == 'cuda' else '', flush=True)

    train_set = VideoClips(args.data_path, 'train', ep_len=args.ep_len, max_videos=args.max_train_videos)
    val_set = VideoClips(args.data_path, 'validation', ep_len=args.ep_len)
    loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                         pin_memory=device.type == 'cuda', drop_last=True, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)
    print(f'train clips: {len(train_set):,}  val clips: {len(val_set):,}  steps/epoch: {len(train_loader):,}', flush=True)

    model = STEVE(args)
    optimizer_state, global_step, best_val = None, 0, math.inf
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location='cpu'))
        print(f'initialised from {args.init}', flush=True)
    curriculum = Curriculum(args.steps, args.curriculum_stages, args.blur_sigma, args.saturation) \
        if args.curriculum_stages > 0 else None
    diet = lambda step: curriculum(step) if curriculum else (args.blur_sigma, args.saturation)
    ckpt_path = args.resume or os.path.join(args.out_dir, 'checkpoint.pt')
    if os.path.isfile(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location='cpu')
        model.load_state_dict(ckpt['model'])
        optimizer_state, global_step, best_val = ckpt['optimizer'], ckpt['global_step'], ckpt['best_val_loss']
        print(f'resumed from {ckpt_path} at step {global_step:,}', flush=True)

    model = model.to(device)
    use_dp = device.type == 'cuda' and torch.cuda.device_count() > 1
    if use_dp:
        model = DP(model)
    core = model.module if use_dp else model

    optimizer = Adam([
        {'params': (x[1] for x in model.named_parameters() if 'dvae' in x[0]), 'lr': args.lr_dvae},
        {'params': (x[1] for x in model.named_parameters() if 'steve_encoder' in x[0]), 'lr': 0.0},
        {'params': (x[1] for x in model.named_parameters() if 'steve_decoder' in x[0]), 'lr': 0.0},
    ])
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)

    def save(path_name):
        torch.save({'model': core.state_dict(), 'optimizer': optimizer.state_dict(),
                    'global_step': global_step, 'best_val_loss': best_val, 'args': vars(args)},
                   os.path.join(args.out_dir, path_name + '.tmp'))
        os.replace(os.path.join(args.out_dir, path_name + '.tmp'), os.path.join(args.out_dir, path_name))

    @torch.no_grad()
    def validate(tau, sigma, sat):
        model.eval()
        ce_sum = mse_sum = 0.
        n = 0
        for i, video in enumerate(val_loader):
            if i >= args.val_batches:
                break
            shown = apply_diet(video.to(device), sigma, sat)
            _, ce, mse, attns = model(shown, tau, args.hard)
            ce_sum += ce.mean().item(); mse_sum += mse.mean().item(); n += 1
        # save a visualisation of the last batch: input | dVAE recon | per-slot attention
        vis = torch.cat([shown[:8, 0, None], attns[:8, 0]], dim=1).flatten(end_dim=1)
        vutils.save_image(vis, os.path.join(args.out_dir, f'val_attn_step{global_step:07d}.png'),
                          nrow=args.num_slots + 1, pad_value=0.8)
        model.train()
        return ce_sum / n, mse_sum / n

    log = open(os.path.join(args.out_dir, 'log.jsonl'), 'a')
    last_ckpt = time.time()
    model.train()
    done = global_step >= args.steps
    t_log = time.time()
    while not done:
        for video in train_loader:
            tau = cosine_anneal(global_step, args.tau_start, args.tau_final, 0, args.tau_steps)
            lr_warmup = linear_warmup(global_step, 0., 1.0, 0., args.lr_warmup_steps)
            lr_decay = math.exp(global_step / args.lr_half_life * math.log(0.5))
            optimizer.param_groups[0]['lr'] = args.lr_dvae
            optimizer.param_groups[1]['lr'] = lr_decay * lr_warmup * args.lr_enc
            optimizer.param_groups[2]['lr'] = lr_decay * lr_warmup * args.lr_dec

            sigma, sat = diet(global_step)
            video = apply_diet(video.to(device, non_blocking=True), sigma, sat)
            optimizer.zero_grad(set_to_none=True)
            _, cross_entropy, mse, _ = model(video, tau, args.hard)
            cross_entropy, mse = cross_entropy.mean(), mse.mean()
            loss = mse + cross_entropy
            loss.backward()
            clip_grad_norm_(model.parameters(), args.clip, 'inf')
            optimizer.step()
            global_step += 1

            if global_step % args.log_every == 0:
                rate = args.log_every / (time.time() - t_log); t_log = time.time()
                rec = dict(step=global_step, loss=loss.item(), ce=cross_entropy.item(), mse=mse.item(), tau=tau,
                           lr_enc=optimizer.param_groups[1]['lr'], blur=sigma, sat=sat, it_per_s=rate)
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()

            if global_step % args.val_every == 0 or global_step == args.steps:
                ce, m = validate(tau, sigma, sat)
                val_loss = ce + m
                rec = dict(step=global_step, val_loss=val_loss, val_ce=ce, val_mse=m, blur=sigma, sat=sat)
                print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + '\n'); log.flush()
                if val_loss < best_val:
                    best_val = val_loss
                    torch.save(core.state_dict(), os.path.join(args.out_dir, 'best_model.pt'))
                save('checkpoint.pt'); last_ckpt = time.time()

            out_of_time = args.max_minutes is not None and (time.time() - t_start) / 60 > args.max_minutes
            if time.time() - last_ckpt > args.ckpt_every_min * 60 or out_of_time:
                save('checkpoint.pt'); last_ckpt = time.time()
                print(f'checkpoint saved at step {global_step:,}', flush=True)
            if global_step >= args.steps or out_of_time:
                done = True
                break

    save('checkpoint.pt')
    torch.save(core.state_dict(), os.path.join(args.out_dir, 'final_model.pt'))
    print(f'stopped at step {global_step:,} / {args.steps:,} after {(time.time() - t_start) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
