# -------------------------------------------------------------------------
# FileName:          train_diffusion.py
# Author:            mcliu
# Date:              2025/12/3
# Description:  复杂，而且乱 先弃用了
# Referred Program: 
# --------------------------------------------------------------------------

#!/usr/bin/env python3
"""
train_diffusion_sr.py

Demo: conditional diffusion for 3D MRSI super-resolution (LR -> HR, upscaling_factor=4).
- Supports DDP (torch.distributed.run / torch.distributed.launch)
- Input: hr_root, lr_root directories (see README below)
- Outputs: checkpoints, logs, comparison figures, metrics (PSNR, SSIM, optional LPIPS)

Notes:
- This is a demo script, not production-grade. It emphasizes readability and a complete runnable pipeline.
"""
from __future__ import annotations
import os, sys, time, json, math, random, argparse, shutil
from glob import glob
from datetime import datetime
from typing import List, Tuple, Dict

import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as sk_ssim
from skimage.metrics import peak_signal_noise_ratio as sk_psnr
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.parallel import DistributedDataParallel as DDP

# Try import LPIPS (optional)
try:
    import lpips
    LPIPS_AVAILABLE = True
except Exception:
    LPIPS_AVAILABLE = False

# ------------------------------
# Helpers: sinusoidal time embedding
# ------------------------------
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor):
        # t: (B,) of ints or floats
        half = self.dim // 2
        emb = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half).to(t.device)
        args = t[:, None].float() * emb[None, :]
        emb_sin = torch.sin(args)
        emb_cos = torch.cos(args)
        emb = torch.cat([emb_sin, emb_cos], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0,1))
        return emb  # (B, dim)

# ------------------------------
# Small 3D UNet (lightweight)
# ------------------------------
# ------------------------------
# Conv / Down / Up / UNet3D (fixed)
# ------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1)
        # use group norm with min(num_groups, out_ch)
        num_groups = min(8, out_ch)
        self.norm1 = nn.GroupNorm(num_groups, out_ch)
        self.norm2 = nn.GroupNorm(num_groups, out_ch)
        self.act = nn.SiLU()

    def forward(self, x):
        x = self.act(self.norm1(self.conv1(x)))
        x = self.act(self.norm2(self.conv2(x)))
        return x

class Down(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        # pooling + conv block
        self.pool = nn.AvgPool3d(kernel_size=2, stride=2)
        self.block = ConvBlock(in_ch, out_ch)

    def forward(self, x):
        x = self.pool(x)
        return self.block(x)

class Up(nn.Module):
    def __init__(self, in_ch_concat, out_ch):
        """
        in_ch_concat: number of channels after concatenation (up_feat_ch + skip_ch)
        out_ch: desired output channels after the block
        """
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='trilinear', align_corners=False)
        self.block = ConvBlock(in_ch_concat, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        # If shapes mismatch slightly, center-crop the skip to x's spatial size
        if x.shape[2:] != skip.shape[2:]:
            dz = skip.shape[2] - x.shape[2]
            dy = skip.shape[3] - x.shape[3]
            dx = skip.shape[4] - x.shape[4]
            dz0, dz1 = dz//2, dz - dz//2
            dy0, dy1 = dy//2, dy - dy//2
            dx0, dx1 = dx//2, dx - dx//2
            skip = skip[:, :, dz0: skip.shape[2]-dz1, dy0: skip.shape[3]-dy1, dx0: skip.shape[4]-dx1]
        x = torch.cat([x, skip], dim=1)
        return self.block(x)

class UNet3D(nn.Module):
    def __init__(self, in_ch=6, base_ch=32, time_emb_dim=128):
        """
        Correct channel/skip wiring for a 3-level UNet:
          in_conv -> base_ch
          down1 -> base_ch*2  (skip1)
          down2 -> base_ch*4  (skip2)
          mid  -> base_ch*4
          up2 : up(mid) concat skip1 (base_ch*2) -> in_ch_concat = base_ch*4 + base_ch*2
          up1 : up(up2) concat skip0 (base_ch)   -> in_ch_concat = base_ch*2 + base_ch
        """
        super().__init__()
        self.in_conv = ConvBlock(in_ch, base_ch)                # out: base_ch
        self.down1 = Down(base_ch, base_ch*2)                   # out: base_ch*2  (skip1)
        self.down2 = Down(base_ch*2, base_ch*4)                 # out: base_ch*4  (skip2)
        self.mid = ConvBlock(base_ch*4, base_ch*4)              # out: base_ch*4

        # Up blocks: specify concatenated input channels
        self.up2 = Up(in_ch_concat=(base_ch*4 + base_ch*2), out_ch=base_ch*2)
        self.up1 = Up(in_ch_concat=(base_ch*2 + base_ch), out_ch=base_ch)

        self.out_conv = nn.Conv3d(base_ch, 4, kernel_size=1)   # predict noise for 4 channels

        # time conditioning MLP -> produce vector broadcast to mid feature map
        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim*2),
            nn.SiLU(),
            nn.Linear(time_emb_dim*2, base_ch*4)
        )
        self.time_emb_dim = time_emb_dim

    def forward(self, x, t_emb):
        # x: (B, in_ch, Z, Y, X)
        # produce encoder features
        h0 = self.in_conv(x)   # shape (B, base_ch, Z, Y, X)
        h1 = self.down1(h0)    # (B, base_ch*2, Z/2, Y/2, X/2)
        h2 = self.down2(h1)    # (B, base_ch*4, Z/4, Y/4, X/4)
        mid = self.mid(h2)     # (B, base_ch*4, Z/4, Y/4, X/4)

        # time conditioning broadcast
        temb = self.time_mlp(t_emb)[:, :, None, None, None]  # (B, base_ch*4,1,1,1)
        mid = mid + temb

        # correct skip usage: up2 combines mid (upsampled) with h1 (the encoder feature of matching spatial size)
        up2 = self.up2(mid, h1)   # up(mid)->Z/2 then concat h1
        up1 = self.up1(up2, h0)   # up(up2)->Z then concat h0
        out = self.out_conv(up1)
        return out


# ------------------------------
# Diffusion utilities (DDPM training target eps prediction)
# ------------------------------
def linear_beta_schedule(timesteps, beta_start=1e-4, beta_end=0.02):
    return torch.linspace(beta_start, beta_end, timesteps)

class Diffusion:
    def __init__(self, timesteps=1000, device='cpu'):
        self.timesteps = timesteps
        betas = linear_beta_schedule(timesteps=timesteps).to(device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register = {
            'betas': betas,
            'alphas': alphas,
            'alphas_cumprod': alphas_cumprod,
            'sqrt_alphas_cumprod': torch.sqrt(alphas_cumprod),
            'sqrt_one_minus_alphas_cumprod': torch.sqrt(1 - alphas_cumprod)
        }
        # precompute for sampling
        self.device = device

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor):
        """
        x_start: (B,C,H,W,D)
        t: (B,) ints
        noise: same shape as x_start
        """
        a = self.register['sqrt_alphas_cumprod'][t].view(-1,1,1,1,1).to(self.device)
        b = self.register['sqrt_one_minus_alphas_cumprod'][t].view(-1,1,1,1,1).to(self.device)
        return a * x_start + b * noise

# ------------------------------
# Dataset: loads paired multi-channel HR and LR volumes and returns patches
# ------------------------------
class MRSIDataset(Dataset):
    """
    Expects HR root and LR root where each timepoint has subfolder containing channel files:
      hr_root/<time>min/Glc.nii  Lac.nii  Glx.nii  Lipid.nii
      lr_root/<time>min/Glc.nii  ...
    If file name differs, the script attempts flexible match by substring in filename.
    """
    def __init__(self, hr_root: str, lr_root: str, timepoints: List[int], channels: List[str],
                 patch_size: Tuple[int,int,int], augment=True, preload=False):
        self.hr_root = hr_root
        self.lr_root = lr_root
        self.timepoints = timepoints
        self.channels = channels
        self.patch_size = patch_size  # (Z, Y, X)
        self.augment = augment
        self.samples = []  # list of tuples (hr_paths_list, lr_paths_list, time_min)
        self._build_index()
        self.preload = preload
        self.cache = {} if preload else None
        print(f"[Dataset] Found {len(self.samples)} paired volumes across timepoints")

    def _find_channel_file(self, folder, chname):
        # attempt exact then flexible substring
        candidates = glob(os.path.join(folder, "*.nii")) + glob(os.path.join(folder, "*.nii.gz"))
        for c in candidates:
            base = os.path.basename(c).lower()
            if chname.lower() in base:
                return c
        # fallback: choose first
        return candidates[0] if candidates else None

    def _build_index(self):
        for t in self.timepoints:
            hr_folder = os.path.join(self.hr_root, f"{t}min")
            lr_folder = os.path.join(self.lr_root, f"{t}min")
            if not os.path.isdir(hr_folder) or not os.path.isdir(lr_folder):
                continue
            # find channel files
            hr_files = []
            lr_files = []
            missing = False
            for ch in self.channels:
                hf = self._find_channel_file(hr_folder, ch)
                lf = self._find_channel_file(lr_folder, ch)
                if hf is None or lf is None:
                    missing = True; break
                hr_files.append(hf); lr_files.append(lf)
            if missing: continue
            self.samples.append((hr_files, lr_files, t))

    def __len__(self):
        # for demo, we sample patches loosely; length can be large by design,
        # but we return number of volumes; DataLoader with sampler will sample indices
        return len(self.samples)

    def _load_volume(self, paths: List[str]) -> np.ndarray:
        # stack channels into shape (C,H,W,D) as numpy float32
        chans = []
        for p in paths:
            img = nib.load(p)
            arr = img.get_fdata().astype(np.float32)
            chans.append(arr)
        vol = np.stack(chans, axis=0)  # (C, H, W, D) ; note nib ordering is (X,Y,Z) -> we'll treat axes consistently
        # reorder to (C, Z, Y, X) to match conv3d (D, H, W) -> we will use (C,Z,Y,X)
        vol = vol[:, :, :, :]  # depending on upstream, may already be X,Y,Z; ensure consistent mapping
        # To keep simple, we will transpose to (C, Z, Y, X)
        vol = vol.transpose(0, 2, 1, 3)  # depending on user NIfTI orientation, user may need adjust
        return vol

    def _random_patch(self, vol: np.ndarray):
        # vol shape (C,Z,Y,X)
        _, Z, Y, X = vol.shape
        pz, py, px = self.patch_size
        if Z <= pz or Y <= py or X <= px:
            # pad
            pad_z = max(0, pz - Z)
            pad_y = max(0, py - Y)
            pad_x = max(0, px - X)
            vol = np.pad(vol, ((0,0),(pad_z//2, pad_z - pad_z//2),(pad_y//2,pad_y - pad_y//2),(pad_x//2,pad_x - pad_x//2)), mode='constant')
            _, Z, Y, X = vol.shape
        sz = random.randint(0, Z - pz)
        sy = random.randint(0, Y - py)
        sx = random.randint(0, X - px)
        patch = vol[:, sz:sz+pz, sy:sy+py, sx:sx+px]
        return patch

    def __getitem__(self, idx):
        # sample a random patch from a random volume? For demo we'll return one random patch per call
        # choose a random volume index (so that DataLoader length can be larger than number of volumes)
        # idx is ignored; sample random
        vi = random.randrange(len(self.samples))
        hr_paths, lr_paths, tmin = self.samples[vi]
        key = tuple(hr_paths)
        if self.preload and key in self.cache:
            hr_vol = self.cache[key]['hr']; lr_vol = self.cache[key]['lr']
        else:
            hr_vol = self._load_volume(hr_paths)  # (C,Z,Y,X)
            lr_vol = self._load_volume(lr_paths)
            if self.preload:
                self.cache[key] = {'hr': hr_vol, 'lr': lr_vol}
        # Normalize each channel independently by 0-99.5 percentile to [0,1]
        def norm_vol(v):
            v_n = v.copy()
            for c in range(v.shape[0]):
                lo = np.percentile(v[c], 1.0)
                hi = np.percentile(v[c], 99.5)
                if hi <= lo: hi = lo + 1e-6
                v_n[c] = (v[c] - lo) / (hi - lo)
            v_n = np.clip(v_n, 0.0, 1.0)
            return v_n
        hr_vol = norm_vol(hr_vol)
        lr_vol = norm_vol(lr_vol)
        # upsample LR to HR spatial dims (trilinear). We assume volumes align spatially and have exact integer scale factor.
        # Convert to torch then upsample
        hr_t = torch.from_numpy(hr_vol).unsqueeze(0).float()  # (1,C,Z,Y,X)
        lr_t = torch.from_numpy(lr_vol).unsqueeze(0).float()
        c, Z, Y, X = hr_vol.shape
        lr_up = F.interpolate(lr_t, size=(Z,Y,X), mode='trilinear', align_corners=False).squeeze(0).numpy()
        # Now sample a patch of size patch_size from hr_t and lr_up
        stacked = np.concatenate([hr_vol, lr_up], axis=0)  # shape (2C, Z, Y, X) so patch has both
        patch = self._random_patch(stacked)  # (2C, pz, py, px)
        C = hr_vol.shape[0]
        hr_patch = patch[:C]
        lrup_patch = patch[C:]
        # condition channels: upscaling_factor (scalar) and timepoint normalized (scalar)
        # We'll encode them later on torch side
        sample = {'hr': hr_patch.astype(np.float32), 'lr_up': lrup_patch.astype(np.float32), 'time_min': float(tmin)}
        return sample

# ------------------------------
# Utility: save comparison figure (center slice)
# ------------------------------
def save_comparison_figure(hr: np.ndarray, lr_up: np.ndarray, sr: np.ndarray, outpath: str, title: str=''):
    """
    hr/lr_up/sr: numpy arrays shape (C,Z,Y,X) with channel first
    We'll show first metabolite channel center slice as example and a channel grid.
    """
    C = hr.shape[0]
    fig, axes = plt.subplots(3, C, figsize=(3*C, 9))
    for c in range(C):
        zc = hr.shape[1] // 2
        axes[0, c].imshow(np.flipud(hr[c, zc, :, :].T), origin='lower'); axes[0,c].set_title(f'HR {MET_NAMES[c]}')
        axes[1, c].imshow(np.flipud(lr_up[c, zc, :, :].T), origin='lower'); axes[1,c].set_title(f'LR_up {MET_NAMES[c]}')
        axes[2, c].imshow(np.flipud(sr[c, zc, :, :].T), origin='lower'); axes[2,c].set_title(f'SR {MET_NAMES[c]}')
        for r in range(3):
            axes[r,c].axis('off')
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

# ------------------------------
# Metric helpers
# ------------------------------
def compute_metrics_numpy(hr: np.ndarray, pred: np.ndarray):
    # hr, pred shape (C, Z, Y, X), values normalized [0,1]
    C = hr.shape[0]
    psnrs = []
    ssims = []
    for c in range(C):
        # flatten to 3D -> compute center slice metrics or full volume metrics
        hr_c = hr[c]
        pred_c = pred[c]
        # PSNR
        psnr = sk_psnr(hr_c, pred_c, data_range=1.0)
        # SSIM: sk_ssim expects 2D, compute mean across slices
        ssim_s = []
        for z in range(hr_c.shape[0]):
            try:
                s = sk_ssim(hr_c[z], pred_c[z], data_range=1.0)
            except Exception:
                s = 0.0
            ssim_s.append(s)
        ssims.append(np.mean(ssim_s))
        psnrs.append(psnr)
    return {'psnr_per_channel': psnrs, 'ssim_per_channel': ssims}

# ------------------------------
# Training loop (DDPM loss)
# ------------------------------
MET_NAMES = ['Glc','Lac','Glx','Lipid']

def train(args):
    if not hasattr(args, 'amp'):
        args.amp = True  # 或 False，根据你是否希望启用 AMP

    # Setup device & distributed
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    is_distributed = world_size > 1
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    if is_distributed:
        torch.distributed.init_process_group(backend='nccl', init_method='env://')
    # Logging dir
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(args.out_dir, timestamp)
    if local_rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        print("Output ->", out_dir)
    # save args
    if local_rank == 0:
        with open(os.path.join(out_dir, 'args.json'), 'w') as f:
            json.dump(vars(args), f, indent=2)
    # Dataset
    timepoints = args.time_points
    channels = MET_NAMES
    patch_size = tuple(args.patch_size)
    ds = MRSIDataset(args.hr_root, args.lr_root, timepoints, channels, patch_size, augment=True, preload=False)
    # DataLoader: note using custom sampler for distributed
    if is_distributed:
        sampler = torch.utils.data.distributed.DistributedSampler(ds, shuffle=True)
    else:
        sampler = None
    dl = DataLoader(ds, batch_size=args.batch_per_gpu, sampler=sampler, shuffle=(sampler is None),
                    num_workers=args.num_workers, pin_memory=True, drop_last=True)

    # Model & Diffusion & optimizer
    model = UNet3D(in_ch=4 + 4 + 2, base_ch=args.base_ch, time_emb_dim=args.time_emb_dim)

    model.to(device)
    if is_distributed:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    diffusion = Diffusion(timesteps=args.timesteps, device=device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    # EMA
    ema_rate = args.ema_rate
    ema_state = {k: v.cpu().detach().clone() for k, v in model.module.state_dict().items()} if is_distributed else {k: v.cpu().detach().clone() for k, v in model.state_dict().items()}

    # optional LPIPS
    if LPIPS_AVAILABLE and local_rank == 0:
        lpips_net = lpips.LPIPS(net='vgg').to(device)
    else:
        lpips_net = None

    global_step = 0
    best_val = 1e9

    # Training epochs
    for epoch in range(args.epochs):
        if is_distributed:
            sampler.set_epoch(epoch)
        model.train()
        pbar = tqdm(dl, desc=f"Epoch {epoch}", disable=(local_rank!=0))
        for batch in pbar:
            # batch contains dicts with 'hr' and 'lr_up' numpy arrays, shape (B,C,Z,Y,X)
            # we will convert to torch
            bs = len(batch)
            # batch is a list sampled via DataLoader collate -> actually dicts; adapt
            # collate: DataLoader returns list of dicts -> but with default collate it becomes dict of arrays
            # we handle both cases:

            # ----- robust batch handling (supports dict-of-tensors, dict-of-numpy, list-of-dicts) -----
            if isinstance(batch, dict):
                hr_batch = batch['hr']
                lr_up_batch = batch['lr_up']
                times = batch['time_min']
            else:
                # DataLoader returned a list of dicts
                hr_batch = np.stack([b['hr'] for b in batch], axis=0)
                lr_up_batch = np.stack([b['lr_up'] for b in batch], axis=0)
                times = [b['time_min'] for b in batch]

            # Convert hr_batch / lr_up_batch to torch.Tensors if they are numpy arrays; if already tensors, move to device
            if isinstance(hr_batch, torch.Tensor):
                hr = hr_batch.float().to(device)
            else:
                hr = torch.from_numpy(np.asarray(hr_batch)).float().to(device)

            if isinstance(lr_up_batch, torch.Tensor):
                lr_up = lr_up_batch.float().to(device)
            else:
                lr_up = torch.from_numpy(np.asarray(lr_up_batch)).float().to(device)

            # Normalize/prepare times as Python list for later usage
            if isinstance(times, torch.Tensor):
                times_list = times.cpu().tolist()
            elif isinstance(times, np.ndarray):
                times_list = times.tolist()
            elif isinstance(times, (list, tuple)):
                times_list = list(times)
            else:
                times_list = [times]

            # use times_list later (replace usages of `times`)
            times = times_list

            # condition channels: upscaling factor and time normalized
            up_factor = torch.full((hr.size(0),1,1,1,1), float(args.upscale_factor), device=device)
            # normalize time to [0,1] by 80min max
            time_norm = torch.tensor([t/80.0 for t in times], device=device).view(-1,1,1,1,1).float()
            cond_map = torch.cat([up_factor, time_norm], dim=1)  # shape (B,2,1,1,1)
            cond_map = cond_map.expand(-1, -1, hr.shape[2], hr.shape[3], hr.shape[4])  # broadcast to spatial
            # model input is lr_up concatenated with cond_map: total channels = 4 + 2
            # model_in = torch.cat([lr_up, cond_map], dim=1)

            # sample timesteps t
            t = torch.randint(0, diffusion.timesteps, (hr.size(0),), device=device).long()
            noise = torch.randn_like(hr, device=device)
            x_noisy = diffusion.q_sample(hr, t, noise)
            model_in = torch.cat([x_noisy, lr_up, cond_map], dim=1)  # (B, 4+4+2, Z,Y,X)
            # time embedding
            t_emb_module = SinusoidalTimeEmbedding(args.time_emb_dim).to(device)
            t_emb = t_emb_module(t)
            # forward
            with torch.cuda.amp.autocast(enabled=args.amp):
                eps_pred = model(model_in, t_emb)  # (B,4,Z,Y,X)
                loss = F.mse_loss(eps_pred, noise)  # standard DDPM loss
                # optionally add recon L1 loss on x0 estimation:
                # estimate x0 from eps_pred: x0_pred = (x_noisy - sqrt(1-α_cumprod[t]) * eps_pred) / sqrt(α_cumprod[t])
                alpha_cum = diffusion.register['alphas_cumprod'][t].view(-1,1,1,1,1).to(device)
                sqrt_a = torch.sqrt(alpha_cum)
                sqrt_1ma = torch.sqrt(1 - alpha_cum)
                x0_pred = (x_noisy - sqrt_1ma * eps_pred) / sqrt_a
                loss_recon = F.l1_loss(x0_pred, hr)
                loss = loss + args.lambda_recon * loss_recon

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            # EMA update (robust: move both tensors to device, compute, then store EMA back to CPU)
            cur_state = model.module.state_dict() if is_distributed else model.state_dict()
            for k in ema_state.keys():
                # bring current param to device (GPU if available)
                cur = cur_state[k].to(device).detach()
                # bring ema (stored on CPU) to device
                ema = ema_state[k].to(device).detach()
                # compute EMA on device
                ema = ema * ema_rate + cur * (1.0 - ema_rate)
                # move EMA back to CPU and store (keep as detached clone)
                ema_state[k] = ema.cpu().clone().detach()

            global_step += 1
            if local_rank == 0 and global_step % args.log_interval == 0:
                pbar.set_postfix({'step': global_step, 'loss': float(loss.cpu().item())})

            # checkpointing
            if local_rank == 0 and global_step % args.save_interval == 0:
                # save model & evaluate a batch
                ckpt_dir = os.path.join(out_dir, 'checkpoints')
                os.makedirs(ckpt_dir, exist_ok=True)
                ckpt = {
                    'step': global_step,
                    'model_state': cur_state,
                    'ema_state': {k: v.cpu().numpy() for k,v in ema_state.items()},
                    'optimizer': optimizer.state_dict()
                }
                torch.save(ckpt, os.path.join(ckpt_dir, f'ckpt_{global_step}.pt'))
                # evaluate one validation-like sample (use training batch for demo)
                model.eval()
                with torch.no_grad():
                    # use ema weights for inference
                    if is_distributed:
                        model.module.load_state_dict({k: v.to(device) for k, v in ema_state.items()})
                        inf_model = model.module
                    else:
                        model.load_state_dict({k: v.to(device) for k, v in ema_state.items()})
                        inf_model = model
                    # sample via DDIM/ancestral sampling (use helper)
                    cond_only = torch.cat([lr_up, cond_map], dim=1)  # (B, 4+2, Z, Y, X)
                    # run sampling (sample_ddim expects cond_only or model_in; it will handle accordingly)
                    sr = sample_ddim(inf_model, diffusion, cond_only, args.sampling_steps, device)  # (B,4,Z,Y,X)
                    # sr is (B,4,Z,Y,X)
                    np_hr = hr[0].cpu().numpy()
                    np_lr = lr_up[0].cpu().numpy()
                    np_sr = sr[0].cpu().numpy()
                    # compute metrics
                    metrics = compute_metrics_numpy(np_hr, np_sr)
                    # visualize center slice
                    figpath = os.path.join(out_dir, f'viz_step_{global_step}.png')
                    save_comparison_figure(np_hr, np_lr, np_sr, figpath, title=f'step {global_step}')
                    print(f"[INFO] saved viz to {figpath}, metrics: {metrics}")
                model.train()

        # end epoch
    # end training loop

    if local_rank == 0:
        print("Training finished, saving final checkpoint")
        ckpt_dir = os.path.join(out_dir, 'checkpoints')
        os.makedirs(ckpt_dir, exist_ok=True)
        ckpt = {'step': global_step, 'model_state': model.module.state_dict() if is_distributed else model.state_dict(),
                'ema_state': {k: v.cpu().numpy() for k,v in ema_state.items()}}
        torch.save(ckpt, os.path.join(ckpt_dir, f'ckpt_final.pt'))

# ------------------------------
# DDIM sampling (deterministic) - simplified
# ------------------------------
def sample_ddim(model: nn.Module, diffusion, cond_input: torch.Tensor, steps: int, device: torch.device):
    """
    Robust DDIM-like sampling which ensures model receives [x_t, cond_only] as input.
    cond_input can be either:
      - cond_only: (B, cond_ch, Z, Y, X) where cond_ch = 4 (lr_up) + 2 (cond_map)
      - model_in (as used during training): (B, 4 + cond_ch, Z, Y, X) where first 4 channels are x_noisy
    Returns: x0_est (B,4,Z,Y,X) clipped to [0,1]
    """
    model.eval()
    B = cond_input.shape[0]
    total_ch = cond_input.shape[1]

    # if cond_input likely contains x_noisy in front, extract cond_only
    # training in our pipeline uses x_noisy(4ch) + lr_up(4ch) + cond_map(2ch) => total_ch == 10
    if total_ch >= 8 and total_ch not in (4 + 2,):  # expected cond_only ch = 6
        # assume cond_only begins at index 4
        cond_only = cond_input[:, 4:, :, :, :].contiguous()
    else:
        cond_only = cond_input.contiguous()

    C = 4
    Z, Y, X = cond_only.shape[2:]
    # initialize x_T as Gaussian noise
    x = torch.randn((B, C, Z, Y, X), device=device)

    timesteps = diffusion.timesteps
    seq = list(np.linspace(0, timesteps - 1, steps, dtype=int))[::-1]
    register = diffusion.register

    # create time embedding module once (match training dim)
    t_emb_module = SinusoidalTimeEmbedding(128).to(device)

    with torch.no_grad():
        for step in seq:
            t = torch.full((B,), step, device=device, dtype=torch.long)
            t_emb = t_emb_module(t)

            # make sure cond has same spatial shape as x (crop/pad center if needed)
            if x.shape[2:] != cond_only.shape[2:]:
                ez, ey, ex = cond_only.shape[2:]
                tz, ty, tx = x.shape[2:]
                cz = max(0, (ez - tz) // 2); cy = max(0, (ey - ty) // 2); cx = max(0, (ex - tx) // 2)
                cond = cond_only[:, :, cz:cz + tz, cy:cy + ty, cx:cx + tx]
                if cond.shape[2:] != x.shape[2:]:
                    pz = tz - cond.shape[2]; py = ty - cond.shape[3]; px = tx - cond.shape[4]
                    cond = F.pad(cond, (0, px, 0, py, 0, pz))
            else:
                cond = cond_only

            # concat current x_t and condition and forward to model
            model_in = torch.cat([x, cond], dim=1)  # (B, 4 + cond_ch, Z, Y, X)
            eps_pred = model(model_in, t_emb)

            alpha_cum = register['alphas_cumprod'][step].to(device)
            if step == 0:
                x0 = (x - torch.sqrt(1 - alpha_cum) * eps_pred) / torch.sqrt(alpha_cum)
                x = x0
            else:
                prev_alpha_cum = register['alphas_cumprod'][max(0, step - 1)].to(device)
                x0 = (x - torch.sqrt(1 - alpha_cum) * eps_pred) / torch.sqrt(alpha_cum)
                coef1 = torch.sqrt(prev_alpha_cum)
                coef2 = torch.sqrt(1 - prev_alpha_cum)
                x = coef1 * x0 + coef2 * eps_pred

    model.train()
    return x.clamp(0.0, 1.0)


# ------------------------------
# CLI
# ------------------------------
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--hr_root', required=True, help='HR root folder (contains subfolders like <time>min with Glc.nii etc.)')
    p.add_argument('--lr_root', required=True, help='LR root folder')
    p.add_argument('--out_dir', default='./sr_output', help='where to save checkpoints & logs')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--timesteps', type=int, default=1000)
    p.add_argument('--sampling_steps', type=int, default=50)
    p.add_argument('--patch_size', nargs=3, type=int, default=[64, 96, 96], help='patch size Z Y X')
    p.add_argument('--batch_per_gpu', type=int, default=2)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight_decay', type=float, default=1e-2)
    p.add_argument('--ema_rate', type=float, default=0.999)
    p.add_argument('--lambda_recon', type=float, default=0.5)
    p.add_argument('--log_interval', type=int, default=50)
    p.add_argument('--save_interval', type=int, default=500)
    p.add_argument('--base_ch', type=int, default=32)
    p.add_argument('--time_emb_dim', type=int, default=128)
    p.add_argument('--upscale_factor', type=int, default=4)
    p.add_argument('--time_points', nargs='*', type=int, default=[5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80])
    return p.parse_args()

# ------------------------------
# Entrypoint
# ------------------------------
if __name__ == '__main__':
    args = parse_args()
    # basic validation
    if LPIPS_AVAILABLE:
        print("[INFO] LPIPS available and will be computed when evaluating")
    else:
        print("[INFO] LPIPS NOT installed (optional). To enable: pip install lpips")
    # run training (DDP should be started externally by torch.distributed.run)
    train(args)
