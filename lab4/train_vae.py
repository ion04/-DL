#!/usr/bin/env python3
"""
Lab 4: Convolutional VAE for CelebA Image Compression
- VAE with conv blocks, multiple upsampling methods
- Metrics: MS-SSIM, LPIPS, PSNR, BPP
- Rate-distortion curves (BPP vs quality)
- Gradient clipping mandatory
"""
import os
import sys
import argparse
import json
import time
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from PIL import Image
from pathlib import Path
from torchvision.utils import save_image
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / 'data' / 'celeba'
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from codec import coded_metrics
from pytorch_msssim import ms_ssim, ssim
import lpips

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ==================== VAE Components ====================

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1, downsample=False):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1)
        self.norm = nn.GroupNorm(8, out_ch)
        self.act = nn.SiLU()
        self.downsample = downsample
        if downsample:
            self.pool = nn.AvgPool2d(2)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        if self.downsample:
            x = self.pool(x)
        return x


class UpConvBlock(nn.Module):
    """Multiple upsampling methods"""
    def __init__(self, in_ch, out_ch, method='transposed'):
        super().__init__()
        self.method = method
        
        if method == 'transposed':
            self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1)
        elif method == 'interpolate':
            self.up = nn.Sequential(
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.Conv2d(in_ch, out_ch, 3, padding=1)
            )
        elif method == 'subpixel':
            self.up = nn.Sequential(
                nn.Conv2d(in_ch, out_ch * 4, 3, padding=1),
                nn.PixelShuffle(2)
            )
        elif method == 'maxunpool':
            # Need to store indices from encoder
            self.up = nn.Sequential(
                nn.MaxUnpool2d(2),
                nn.Conv2d(in_ch, out_ch, 3, padding=1)
            )
        else:
            raise ValueError(f"Unknown method: {method}")
        
        self.norm = nn.GroupNorm(8, out_ch)
        self.act = nn.SiLU()
    
    def forward(self, x, indices=None):
        if self.method == 'maxunpool':
            x = self.up[0](x, indices)
            x = self.up[1](x)
        else:
            x = self.up(x)
        x = self.norm(x)
        x = self.act(x)
        return x


class Encoder(nn.Module):
    def __init__(self, latent_dim=256, channels=[64, 128, 256, 512]):
        super().__init__()
        self.channels = channels
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels[0], 3, padding=1),
            nn.GroupNorm(8, channels[0]),
            nn.SiLU()
        )
        
        self.blocks = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.blocks.append(ConvBlock(channels[i], channels[i+1], downsample=True))
        
        self.to_mu = nn.Conv2d(channels[-1], latent_dim, 1)
        self.to_logvar = nn.Conv2d(channels[-1], latent_dim, 1)
    
    def forward(self, x):
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        mu = self.to_mu(x)
        logvar = self.to_logvar(x)
        return mu, logvar


class Decoder(nn.Module):
    def __init__(self, latent_dim=256, channels=[512, 256, 128, 64], upsample_method='transposed'):
        super().__init__()
        self.channels = channels
        self.upsample_method = upsample_method
        
        self.from_latent = nn.Conv2d(latent_dim, channels[0], 1)
        
        self.blocks = nn.ModuleList()
        for i in range(len(channels) - 1):
            self.blocks.append(UpConvBlock(channels[i], channels[i+1], method=upsample_method))
        
        self.final = nn.Sequential(
            nn.Conv2d(channels[-1], 3, 3, padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, z):
        x = self.from_latent(z)
        for block in self.blocks:
            x = block(x)
        x = self.final(x)
        return x


class ConvVAE(nn.Module):
    def __init__(self, latent_dim=256, channels=[64, 128, 256, 512], upsample_method='transposed'):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = Encoder(latent_dim, channels)
        self.decoder = Decoder(latent_dim, channels[::-1], upsample_method)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decoder(z)
        return x_recon, mu, logvar
    
    def encode(self, x):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar
    
    def decode(self, z):
        return self.decoder(z)


# ==================== Metrics ====================

def compute_bpp(model, x, mu, logvar):
    """Bits per pixel = (KL + entropy) / (H*W*C)"""
    # KL divergence in bits
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=[1, 2, 3])
    # Convert to bits (divide by ln(2))
    kl_bits = kl / math.log(2)
    # Per pixel
    _, _, h, w = x.shape
    bpp = kl_bits / (h * w * 3)
    return bpp.mean()


def compute_psnr(x_recon, x):
    mse = F.mse_loss(x_recon, x)
    psnr = -10 * torch.log10(mse + 1e-8)
    return psnr


def compute_metrics(x_recon, x, mu, logvar, lpips_fn, bpp_file=None):
    """Compute all metrics"""
    with torch.no_grad():
        bpp_kl = compute_bpp(None, x, mu, logvar).item()
        psnr = compute_psnr(x_recon, x).item()
        h, w = x.shape[-2:]
        win_size = min(7, max(3, min(h, w) // 4 * 2 + 1))
        ms_ssim_val = ms_ssim(x_recon, x, data_range=1.0, size_average=True, win_size=win_size).item()
        # LPIPS expects [-1, 1] range
        lpips_val = lpips_fn((x_recon * 2 - 1), (x * 2 - 1)).mean().item()
    metrics = {
        'bpp': float(np.mean(bpp_file)) if bpp_file is not None else bpp_kl,
        'bpp_kl': bpp_kl,
        'psnr': psnr,
        'ms_ssim': ms_ssim_val,
        'lpips': lpips_val,
    }
    if bpp_file is not None:
        metrics['bpp_file'] = float(np.mean(bpp_file))
    return metrics


# ==================== Losses ====================

def loss_function_v1(x_recon, x, mu, logvar, lambda_bpp=0.01):
    """Loss = λ · BPP + (1 - MS-SSIM)"""
    bpp = compute_bpp(None, x, mu, logvar)
    # Use smaller window for small images
    h, w = x.shape[-2:]
    win_size = min(7, max(3, min(h, w) // 4 * 2 + 1))
    ms_ssim_val = ms_ssim(x_recon, x, data_range=1.0, size_average=True, win_size=win_size)
    loss = lambda_bpp * bpp + (1 - ms_ssim_val)
    return loss, {'bpp': bpp.item(), 'bpp_kl': bpp.item(), 'ms_ssim': ms_ssim_val.item()}


def loss_function_v2(x_recon, x, mu, logvar, lambda_bpp=0.01, alpha=1.0, beta=1.0, gamma=0.1, lpips_fn=None):
    """Loss = λ · BPP + α · MSE + β · (1 - MS-SSIM) + γ · LPIPS"""
    bpp = compute_bpp(None, x, mu, logvar)
    mse = F.mse_loss(x_recon, x)
    h, w = x.shape[-2:]
    win_size = min(7, max(3, min(h, w) // 4 * 2 + 1))
    ms_ssim_val = ms_ssim(x_recon, x, data_range=1.0, size_average=True, win_size=win_size)
    lpips_val = lpips_fn((x_recon * 2 - 1), (x * 2 - 1)).mean()
    
    loss = lambda_bpp * bpp + alpha * mse + beta * (1 - ms_ssim_val) + gamma * lpips_val
    return loss, {
        'bpp': bpp.item(), 'bpp_kl': bpp.item(), 'mse': mse.item(),
        'ms_ssim': ms_ssim_val.item(), 'lpips': lpips_val.item()
    }


# ==================== Data ====================

def find_celeba_parts(data_root):
    data_root = Path(data_root).expanduser().resolve()
    partition_candidates = [
        data_root / 'list_eval_partition.txt',
        data_root.parent / 'list_eval_partition.txt',
    ]
    image_candidates = [
        data_root / 'img_align_celeba' / 'img_align_celeba',
        data_root / 'img_align_celeba',
        data_root / 'images',
        data_root,
    ]
    partition_file = next((p for p in partition_candidates if p.is_file()), None)
    image_dir = next(
        (p for p in image_candidates if p.is_dir() and next(p.iterdir(), None) is not None),
        None
    )
    return partition_file, image_dir


class LocalCelebA(torch.utils.data.Dataset):
    """CelebA dataset from local files"""
    def __init__(self, partition_file, image_dir, split='train', transform=None):
        self.partition_file = Path(partition_file)
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.split_map = {'train': 0, 'valid': 1, 'test': 2}
        self.split = split

        self.splits = {}
        with open(self.partition_file, 'r', encoding='utf-8') as f:
            for line in f:
                fname, split_val = line.strip().split()
                self.splits[fname] = int(split_val)

        self.target_split = self.split_map[self.split]
        self.files = [f for f, s in self.splits.items() if s == self.target_split]
        print(f"CelebA {split}: {len(self.files)} images")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        img_path = self.image_dir / fname
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, 0


def get_celeba_loaders(batch_size=32, img_size=128, data_root=None, train_subset=None):
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
    ])

    env_root = os.environ.get('CELEBA_ROOT')
    data_root = Path(data_root or env_root or DEFAULT_DATA_ROOT).expanduser().resolve()
    partition_file, image_dir = find_celeba_parts(data_root)

    if partition_file is not None and image_dir is not None:
        print(f"CelebA data root: {data_root}")
        dataset = LocalCelebA(partition_file, image_dir, split='train', transform=transform)
        val_dataset = LocalCelebA(partition_file, image_dir, split='valid', transform=transform)
        test_dataset = LocalCelebA(partition_file, image_dir, split='test', transform=transform)
        print(f"CelebA loaded: train={len(dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")
    else:
        raise FileNotFoundError(
            f"CelebA not found at {data_root}.\n"
            f"Expected: {data_root / 'list_eval_partition.txt'}\n"
            f"and images in {data_root / 'img_align_celeba'} (or directly in {data_root}).\n"
            f"Set CELEBA_ROOT or pass data_root=... to get_celeba_loaders()."
        )

    if train_subset is not None and 0 < train_subset < len(dataset):
        indices = random.Random(42).sample(range(len(dataset)), train_subset)
        dataset = torch.utils.data.Subset(dataset, indices)
        print(f"Train subset: {len(dataset)} images")

    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    return train_loader, val_loader, test_loader


# ==================== Training ====================

def train_epoch(model, loader, optimizer, loss_fn, lpips_fn, lambda_bpp, grad_clip=1.0, loss_version='v1', alpha=1.0, beta=1.0, gamma=0.1):
    model.train()
    total_loss = 0
    metrics_sum = {}
    count = 0
    
    for batch in tqdm(loader, desc="Training", leave=False):
        if isinstance(batch, (list, tuple)):
            x = batch[0].to(device)
        else:
            x = batch.to(device)
        
        optimizer.zero_grad()
        
        x_recon, mu, logvar = model(x)
        
        if loss_version == 'v1':
            loss, metrics = loss_function_v1(x_recon, x, mu, logvar, lambda_bpp)
        else:
            loss, metrics = loss_function_v2(x_recon, x, mu, logvar, lambda_bpp, alpha=alpha, beta=beta, gamma=gamma, lpips_fn=lpips_fn)
        
        loss.backward()
        
        # Gradient clipping (mandatory)
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        
        optimizer.step()
        
        total_loss += loss.item()
        for k, v in metrics.items():
            metrics_sum[k] = metrics_sum.get(k, 0) + v
        count += 1
    
    avg_metrics = {k: v / count for k, v in metrics_sum.items()}
    avg_metrics['loss'] = total_loss / count
    return avg_metrics


@torch.no_grad()
def evaluate(model, loader, loss_fn, lpips_fn, lambda_bpp, loss_version='v1', alpha=1.0, beta=1.0, gamma=0.1, codec_config=None):
    model.eval()
    total_loss = 0
    metrics_sum = {}
    count = 0
    
    for batch in tqdm(loader, desc="Evaluating", leave=False):
        if isinstance(batch, (list, tuple)):
            x = batch[0].to(device)
        else:
            x = batch.to(device)
        
        x_recon, mu, logvar = model(x)
        
        if loss_version == 'v1':
            loss, metrics = loss_function_v1(x_recon, x, mu, logvar, lambda_bpp)
        else:
            loss, metrics = loss_function_v2(x_recon, x, mu, logvar, lambda_bpp, alpha=alpha, beta=beta, gamma=gamma, lpips_fn=lpips_fn)
        
        # Additional metrics
        if codec_config is not None and codec_config.get('bpp_mode') == 'file':
            bpp_file, x_coded, clipped = coded_metrics(
                model, x,
                step=codec_config.get('latent_step', 1.0),
                max_symbol=codec_config.get('max_symbol', 8),
                sigma=codec_config.get('prior_sigma', 0.5),
                verify=codec_config.get('codec_verify', 4),
            )
            extra = compute_metrics(x_coded, x, mu, logvar, lpips_fn, bpp_file=bpp_file)
            extra['clipped_symbols'] = clipped
        else:
            extra = compute_metrics(x_recon, x, mu, logvar, lpips_fn)
        metrics.update(extra)
        
        total_loss += loss.item()
        for k, v in metrics.items():
            metrics_sum[k] = metrics_sum.get(k, 0) + v
        count += 1
    
    avg_metrics = {k: v / count for k, v in metrics_sum.items()}
    avg_metrics['loss'] = total_loss / count
    return avg_metrics



# ==================== Rate-Distortion Curves ====================

@torch.no_grad()
def compute_rd_curve(model, test_loader, lpips_fn, lambdas, codec_config=None):
    """Compute metrics at different lambda (BPP) values"""
    model.eval()
    results = {lam: {} for lam in lambdas}
    
    for batch in test_loader:
        if isinstance(batch, (list, tuple)):
            x = batch[0].to(device)
        else:
            x = batch.to(device)
        
        mu, logvar = model.encoder(x)
        bpp_file = None
        if codec_config is not None and codec_config.get('bpp_mode') == 'file':
            bpp_file, x_coded, _ = coded_metrics(
                model, x,
                step=codec_config.get('latent_step', 1.0),
                max_symbol=codec_config.get('max_symbol', 8),
                sigma=codec_config.get('prior_sigma', 0.5),
                verify=codec_config.get('codec_verify', 4),
            )
            x_for_metrics = x_coded
        else:
            z = model.reparameterize(mu, logvar)
            x_for_metrics = model.decoder(z)
        
        for lam in lambdas:
            metrics = compute_metrics(x_for_metrics, x, mu, logvar, lpips_fn, bpp_file=bpp_file)
            for k, v in metrics.items():
                results[lam].setdefault(k, []).append(v)
    
    # Average
    rd_curve = {}
    for lam in lambdas:
        rd_curve[lam] = {k: float(np.mean(v)) for k, v in results[lam].items()}
    
    return rd_curve


def plot_rd_curves(rd_curve, save_path):
    """Plot BPP vs Quality metrics"""
    lambdas = sorted(rd_curve.keys())
    bpps = [rd_curve[lam]['bpp'] for lam in lambdas]
    psnrs = [rd_curve[lam]['psnr'] for lam in lambdas]
    ms_ssims = [rd_curve[lam]['ms_ssim'] for lam in lambdas]
    lpips_vals = [rd_curve[lam]['lpips'] for lam in lambdas]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0, 0].plot(bpps, psnrs, 'o-')
    axes[0, 0].set_xlabel('BPP')
    axes[0, 0].set_ylabel('PSNR (dB)')
    axes[0, 0].set_title('Rate-Distortion: PSNR vs BPP')
    axes[0, 0].grid(True)
    
    axes[0, 1].plot(bpps, ms_ssims, 'o-')
    axes[0, 1].set_xlabel('BPP')
    axes[0, 1].set_ylabel('MS-SSIM')
    axes[0, 1].set_title('Rate-Distortion: MS-SSIM vs BPP')
    axes[0, 1].grid(True)
    
    axes[1, 0].plot(bpps, lpips_vals, 'o-')
    axes[1, 0].set_xlabel('BPP')
    axes[1, 0].set_ylabel('LPIPS')
    axes[1, 0].set_title('Rate-Distortion: LPIPS vs BPP')
    axes[1, 0].grid(True)
    
    # PSNR vs MS-SSIM
    axes[1, 1].plot(psnrs, ms_ssims, 'o-')
    axes[1, 1].set_xlabel('PSNR (dB)')
    axes[1, 1].set_ylabel('MS-SSIM')
    axes[1, 1].set_title('Quality Trade-off')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


# ==================== Main ====================

def main():
    print("=" * 60)
    print("Lab 4: Conv VAE for CelebA Image Compression")
    print("=" * 60)
    
    # Config
    config = {
        'latent_dim': 128,
        'channels': [32, 64, 128, 256],
        'upsample_method': 'transposed',  # 'transposed', 'interpolate', 'subpixel', 'maxunpool'
        'batch_size': 32,
        'img_size': 128,
        'epochs': 20,
        'lr': 1e-4,
        'lambda_bpp': 0.01,
        'grad_clip': 1.0,
        'loss_version': 'v2',  # 'v1' or 'v2'
        'alpha': 1.0, 'beta': 1.0, 'gamma': 0.1,
        'bpp_mode': 'file',
        'latent_step': 1.0,
        'max_symbol': 8,
        'prior_sigma': 0.5,
        'codec_verify': 4,
    }

    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=int(os.environ.get('VAE_EPOCHS', 20)))
    parser.add_argument('--train-subset', type=int, default=int(os.environ.get('VAE_TRAIN_SUBSET', 0)) or None)
    parser.add_argument('--bpp-mode', choices=['kl', 'file'], default='file')
    parser.add_argument('--latent-step', type=float, default=1.0)
    parser.add_argument('--max-symbol', type=int, default=8)
    parser.add_argument('--prior-sigma', type=float, default=0.5)
    parser.add_argument('--codec-verify', type=int, default=4)
    parser.add_argument('--eval-only', action='store_true')
    parser.add_argument('--eval-limit', type=int, default=0)
    args = parser.parse_args()
    config['epochs'] = args.epochs
    train_subset = args.train_subset
    config['train_subset'] = train_subset
    config['bpp_mode'] = args.bpp_mode
    config['latent_step'] = args.latent_step
    config['max_symbol'] = args.max_symbol
    config['prior_sigma'] = args.prior_sigma
    config['codec_verify'] = args.codec_verify
    codec_config = dict(config) if args.bpp_mode == 'file' else None

    print(f"Config: {json.dumps(config, indent=2)}")

    checkpoint_path = SCRIPT_DIR / 'best_vae.pt'
    rd_path = SCRIPT_DIR / 'rd_curves.png'
    results_path = SCRIPT_DIR / 'results.json'
    codec_results_path = SCRIPT_DIR / 'results_codec.json'
    recon_path = SCRIPT_DIR / 'reconstructions.png'

    # Data
    train_loader, val_loader, test_loader = get_celeba_loaders(
        batch_size=config['batch_size'], 
        img_size=config['img_size'],
        train_subset=train_subset
    )
    
    # Model
    model = ConvVAE(
        latent_dim=config['latent_dim'],
        channels=config['channels'],
        upsample_method=config['upsample_method']
    ).to(device)
    
    print(f"Model params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])
    
    # LPIPS
    lpips_fn = lpips.LPIPS(net='alex').to(device)
    
    if args.eval_only:
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        test_for_eval = test_loader
        if args.eval_limit > 0:
            subset = torch.utils.data.Subset(
                test_loader.dataset,
                range(min(args.eval_limit, len(test_loader.dataset)))
            )
            test_for_eval = DataLoader(
                subset, batch_size=config['batch_size'], shuffle=False,
                num_workers=0, pin_memory=True
            )
        test_metrics = evaluate(
            model, test_for_eval, None, lpips_fn, config['lambda_bpp'],
            loss_version=config['loss_version'],
            alpha=config['alpha'], beta=config['beta'], gamma=config['gamma'],
            codec_config=codec_config
        )
        with open(codec_results_path, 'w', encoding='utf-8') as f:
            json.dump({'config': config, 'test_metrics': test_metrics}, f, indent=2, default=str)
        print("\n" + "=" * 60)
        print("TEST RESULTS (codec evaluation)")
        print("=" * 60)
        for k, v in test_metrics.items():
            print(f"  {k}: {v:.4f}")
        print(f"[OK] Codec results saved to {codec_results_path.name}")
        return
    
    # Training loop
    history = {'train': [], 'val': []}
    best_val_loss = float('inf')
    
    for epoch in range(config['epochs']):
        print(f"\nEpoch {epoch+1}/{config['epochs']}")
        
        train_metrics = train_epoch(
            model, train_loader, optimizer,
            None, lpips_fn, config['lambda_bpp'],
            grad_clip=config['grad_clip'],
            loss_version=config['loss_version'],
            alpha=config['alpha'], beta=config['beta'], gamma=config['gamma']
        )
        
        val_metrics = evaluate(
            model, val_loader, None, lpips_fn, config['lambda_bpp'],
            loss_version=config['loss_version'],
            alpha=config['alpha'], beta=config['beta'], gamma=config['gamma'],
            codec_config=codec_config
        )
        
        scheduler.step()
        
        history['train'].append(train_metrics)
        history['val'].append(val_metrics)
        
        print(f"  Train: loss={train_metrics['loss']:.4f}, BPP_KL={train_metrics.get('bpp_kl', 0):.4f}")
        print(f"  Val:   loss={val_metrics['loss']:.4f}, BPP={val_metrics.get('bpp', 0):.4f}, "
              f"BPP_KL={val_metrics.get('bpp_kl', 0):.4f}, PSNR={val_metrics.get('psnr', 0):.2f}, "
              f"MS-SSIM={val_metrics.get('ms_ssim', 0):.4f}, LPIPS={val_metrics.get('lpips', 0):.4f}")
        
        # Save best model
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  [OK] Best model saved to {checkpoint_path.name}")

    # Load best and evaluate on test
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    test_metrics = evaluate(
        model, test_loader, None, lpips_fn, config['lambda_bpp'],
        loss_version=config['loss_version'],
        alpha=config['alpha'], beta=config['beta'], gamma=config['gamma'],
        codec_config=codec_config
    )
    
    print("\n" + "=" * 60)
    print("TEST RESULTS (Best Model)")
    print("=" * 60)
    for k, v in test_metrics.items():
        print(f"  {k}: {v:.4f}")
    
    # Rate-Distortion curves
    print("\nComputing Rate-Distortion curves...")
    lambdas = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
    rd_curve = compute_rd_curve(model, test_loader, lpips_fn, lambdas, codec_config=codec_config)
    
    print("\nRate-Distortion Curve:")
    print(f"{'Lambda':>8} {'BPP':>8} {'PSNR':>8} {'MS-SSIM':>8} {'LPIPS':>8}")
    for lam in lambdas:
        r = rd_curve[lam]
        print(f"{lam:>8} {r['bpp']:>8.4f} {r['psnr']:>8.2f} {r['ms_ssim']:>8.4f} {r['lpips']:>8.4f}")
    
    # Plot curves
    plot_rd_curves(rd_curve, rd_path)
    print(f"[OK] RD curves saved to {rd_path.name}")
    
    # Save results
    results = {
        'config': config,
        'history': history,
        'test_metrics': test_metrics,
        'rd_curve': rd_curve
    }
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, default=str)
    print(f"[OK] Results saved to {results_path.name}")
    
    # Save sample reconstructions
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            x = batch[0][:8].to(device)
            if codec_config is not None and codec_config.get('bpp_mode') == 'file':
                _, x_recon, _ = coded_metrics(
                    model, x,
                    step=codec_config.get('latent_step', 1.0),
                    max_symbol=codec_config.get('max_symbol', 8),
                    sigma=codec_config.get('prior_sigma', 0.5),
                    verify=codec_config.get('codec_verify', 4),
                )
            else:
                x_recon, _, _ = model(x)
            save_image(torch.cat([x, x_recon]), str(recon_path), nrow=8)
            break
    print(f"[OK] Sample reconstructions saved to {recon_path.name}")


if __name__ == "__main__":
    main()