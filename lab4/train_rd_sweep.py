import os
import sys
import csv
import time
import random
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import lpips

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_vae import ConvVAE, device, evaluate, get_celeba_loaders, plot_rd_curves, train_epoch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def limited_loader(loader, limit):
    if not limit or limit >= len(loader.dataset):
        return loader
    subset = Subset(loader.dataset, range(limit))
    return DataLoader(subset, batch_size=loader.batch_size, shuffle=False, num_workers=0, pin_memory=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--lambdas', type=float, nargs='+', default=[0.04, 0.1, 0.25, 0.6])
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--train-subset', type=int, default=4000)
    parser.add_argument('--eval-limit', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--img-size', type=int, default=128)
    parser.add_argument('--latent-dim', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--alpha', type=float, default=1.0)
    parser.add_argument('--beta', type=float, default=1.0)
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--grad-clip', type=float, default=1.0)
    parser.add_argument('--latent-step', type=float, default=1.0)
    parser.add_argument('--max-symbol', type=int, default=8)
    parser.add_argument('--prior-sigma', type=float, default=0.5)
    parser.add_argument('--codec-verify', type=int, default=4)
    parser.add_argument('--out-dir', default='runs/smoke')
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = SCRIPT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    codec_config = {
        'bpp_mode': 'file',
        'latent_step': args.latent_step,
        'max_symbol': args.max_symbol,
        'prior_sigma': args.prior_sigma,
        'codec_verify': args.codec_verify,
    }

    set_seed(args.seed)
    train_loader, val_loader, test_loader = get_celeba_loaders(
        batch_size=args.batch_size,
        img_size=args.img_size,
        train_subset=args.train_subset,
    )
    val_loader = limited_loader(val_loader, args.eval_limit)
    test_loader = limited_loader(test_loader, args.eval_limit)
    lpips_fn = lpips.LPIPS(net='alex').to(device)

    config = {
        'lambdas': args.lambdas,
        'epochs': args.epochs,
        'train_subset': args.train_subset,
        'eval_limit': args.eval_limit,
        'batch_size': args.batch_size,
        'img_size': args.img_size,
        'latent_dim': args.latent_dim,
        'channels': [32, 64, 128, 256],
        'upsample_method': 'transposed',
        'seed': args.seed,
        'lr': args.lr,
        'alpha': args.alpha,
        'beta': args.beta,
        'gamma': args.gamma,
        'grad_clip': args.grad_clip,
        'codec': codec_config,
    }
    with open(out_dir / 'config.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)

    rd_curve = {}
    for lam in args.lambdas:
        set_seed(args.seed)
        started = time.time()
        model = ConvVAE(
            latent_dim=args.latent_dim,
            channels=config['channels'],
            upsample_method=config['upsample_method'],
        ).to(device)
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        history = []

        for epoch in range(args.epochs):
            train_metrics = train_epoch(
                model, train_loader, optimizer, None, lpips_fn, lam,
                grad_clip=args.grad_clip,
                loss_version='v2',
                alpha=args.alpha,
                beta=args.beta,
                gamma=args.gamma,
            )
            val_metrics = evaluate(
                model, val_loader, None, lpips_fn, lam,
                loss_version='v2',
                alpha=args.alpha,
                beta=args.beta,
                gamma=args.gamma,
                codec_config=codec_config,
            )
            scheduler.step()
            history.append({'epoch': epoch + 1, 'train': train_metrics, 'val': val_metrics})
            print(
                f"lambda={lam:g} epoch={epoch + 1}/{args.epochs} "
                f"train_loss={train_metrics['loss']:.4f} "
                f"val_bpp={val_metrics.get('bpp', 0):.4f} "
                f"val_psnr={val_metrics.get('psnr', 0):.2f}",
                flush=True,
            )

        test_metrics = evaluate(
            model, test_loader, None, lpips_fn, lam,
            loss_version='v2',
            alpha=args.alpha,
            beta=args.beta,
            gamma=args.gamma,
            codec_config=codec_config,
        )
        elapsed = time.time() - started
        tag = f"lambda_{lam:g}"
        torch.save(model.state_dict(), out_dir / f"{tag}.pt")
        with open(out_dir / f"{tag}.json", 'w', encoding='utf-8') as f:
            json.dump({'lambda': lam, 'history': history, 'test_metrics': test_metrics, 'seconds': elapsed}, f, indent=2)
        rd_curve[lam] = test_metrics
        print(
            f"[OK] {tag}: bpp={test_metrics['bpp']:.4f} "
            f"bpp_kl={test_metrics.get('bpp_kl', 0):.4f} "
            f"psnr={test_metrics['psnr']:.2f} "
            f"ms_ssim={test_metrics['ms_ssim']:.4f} "
            f"lpips={test_metrics['lpips']:.4f} "
            f"({elapsed / 60:.1f} min)",
            flush=True,
        )

    plot_rd_curves(rd_curve, out_dir / 'rd_curves.png')
    summary_fields = ['lambda', 'bpp_file', 'bpp_kl', 'psnr', 'ms_ssim', 'lpips', 'seconds']
    summary_rows = []
    for lam in sorted(rd_curve):
        metrics = rd_curve[lam]
        row = {
            'lambda': lam,
            'bpp_file': metrics.get('bpp_file', metrics['bpp']),
            'bpp_kl': metrics.get('bpp_kl', 0),
            'psnr': metrics['psnr'],
            'ms_ssim': metrics['ms_ssim'],
            'lpips': metrics['lpips'],
        }
        with open(out_dir / f"lambda_{lam:g}.json", 'r', encoding='utf-8') as f:
            row['seconds'] = json.load(f)['seconds']
        summary_rows.append(row)

    with open(out_dir / 'rd_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary_rows, f, indent=2)
    with open(out_dir / 'rd_summary.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"[OK] RD summary saved to {out_dir / 'rd_summary.json'}")
    print(f"[OK] RD plot saved to {out_dir / 'rd_curves.png'}")


if __name__ == '__main__':
    main()
