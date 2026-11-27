import io
import os
import sys
import csv
import json
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import lpips
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pytorch_msssim import ms_ssim

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_vae import device, get_celeba_loaders


def resolve_path(path):
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = SCRIPT_DIR / path
    return path.resolve()


def load_test_images(limit, img_size, batch_size, data_root):
    _, _, test_loader = get_celeba_loaders(
        batch_size=batch_size,
        img_size=img_size,
        data_root=data_root,
    )
    dataset = test_loader.dataset
    count = min(int(limit), len(dataset))
    images = []
    for idx in tqdm(range(count), desc='Loading test images', leave=False):
        img, _ = dataset[idx]
        images.append(img)
    return torch.stack(images)


def encode_decode(images, codec, quality, img_size):
    to_pil = transforms.ToPILImage()
    to_tensor = transforms.ToTensor()
    buffer = io.BytesIO()
    decoded = []
    bpps = []
    save_args = {'format': codec, 'quality': int(quality)}
    if codec == 'WEBP':
        save_args['method'] = 6
    for img in images:
        pil = to_pil(img)
        buffer.seek(0)
        buffer.truncate(0)
        pil.save(buffer, **save_args)
        data = buffer.getvalue()
        bpps.append(len(data) * 8 / (img_size * img_size))
        buffer.seek(0)
        decoded.append(to_tensor(Image.open(buffer).convert('RGB')))
    return np.asarray(bpps, dtype=np.float64), torch.stack(decoded)


def quality_metrics(original, decoded, lpips_fn, batch_size):
    psnr_values = []
    ms_ssim_values = []
    lpips_values = []
    h, w = original.shape[-2:]
    win_size = min(7, max(3, min(h, w) // 4 * 2 + 1))
    for start in range(0, len(original), batch_size):
        ref = original[start:start + batch_size].to(device)
        out = decoded[start:start + batch_size].to(device)
        mse = F.mse_loss(out, ref, reduction='none').mean(dim=[1, 2, 3])
        psnr_values.append((-10 * torch.log10(mse + 1e-8)).detach().cpu().numpy())
        ms_ssim_values.append(np.full(len(ref), ms_ssim(out, ref, data_range=1.0, size_average=True, win_size=win_size).item()))
        lpips_values.append(lpips_fn(out * 2 - 1, ref * 2 - 1).detach().cpu().numpy().ravel())
    return {
        'psnr': float(np.mean(np.concatenate(psnr_values))),
        'ms_ssim': float(np.mean(np.concatenate(ms_ssim_values))),
        'lpips': float(np.mean(np.concatenate(lpips_values))),
    }


def interpolated_bpp(rows, metric, targets):
    xs = np.array([row[metric] for row in rows], dtype=np.float64)
    ys = np.array([row['bpp'] for row in rows], dtype=np.float64)
    order = np.argsort(xs)
    xs = xs[order]
    ys = ys[order]
    unique_xs, inverse = np.unique(xs, return_inverse=True)
    counts = np.bincount(inverse)
    unique_ys = np.bincount(inverse, weights=ys) / counts
    return np.interp(targets, unique_xs, unique_ys)


def bd_rate_table(vae_rows, baseline_rows):
    result = {}
    for metric in ['psnr', 'ms_ssim', 'lpips']:
        result[metric] = {}
        vae_values = np.array([row[metric] for row in vae_rows], dtype=np.float64)
        for codec in ['JPEG', 'WEBP']:
            rows = [row for row in baseline_rows if row['codec'] == codec]
            base_values = np.array([row[metric] for row in rows], dtype=np.float64)
            low = max(float(vae_values.min()), float(base_values.min()))
            high = min(float(vae_values.max()), float(base_values.max()))
            if high <= low:
                result[metric][codec] = {'overlap': [low, high], 'bd_rate_percent': None, 'points': []}
                continue
            targets = np.linspace(low, high, 9)
            vae_bpp = interpolated_bpp(vae_rows, metric, targets)
            base_bpp = interpolated_bpp(rows, metric, targets)
            points = []
            for target, vae_value, base_value in zip(targets, vae_bpp, base_bpp):
                points.append({
                    'target': float(target),
                    'vae_bpp': float(vae_value),
                    'baseline_bpp': float(base_value),
                    'ratio_percent': float((vae_value / base_value - 1) * 100),
                })
            result[metric][codec] = {
                'overlap': [float(low), float(high)],
                'bd_rate_percent': float((vae_bpp.mean() / base_bpp.mean() - 1) * 100),
                'points': points,
            }
    return result


def plot_curves(vae_rows, baseline_rows, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for ax, metric in zip(axes, ['psnr', 'ms_ssim', 'lpips']):
        vae_bpp = [row['bpp'] for row in vae_rows]
        vae_values = [row[metric] for row in vae_rows]
        vae_labels = [f"λ={row['lambda']:g}" for row in vae_rows]
        for bpp, value, label in zip(vae_bpp, vae_values, vae_labels):
            ax.plot(bpp, value, 'o-', label=label)
        for codec, marker in [('JPEG', 's'), ('WEBP', '^')]:
            rows = [row for row in baseline_rows if row['codec'] == codec]
            ax.plot([row['bpp'] for row in rows], [row[metric] for row in rows], marker + '-', label=codec)
        ax.set_xlabel('BPP')
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--vae-summary', default='runs/medium/rd_summary.json')
    parser.add_argument('--out-dir', default='runs/medium')
    parser.add_argument('--eval-limit', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--img-size', type=int, default=128)
    parser.add_argument('--qualities', type=int, nargs='+', default=[1, 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90])
    parser.add_argument('--data-root', default=None)
    args = parser.parse_args()

    vae_summary_path = resolve_path(args.vae_summary)
    out_dir = resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(vae_summary_path, 'r', encoding='utf-8') as f:
        vae_rows = json.load(f)
    vae_rows = [{
        'lambda': float(row['lambda']),
        'bpp': float(row['bpp_file']),
        'bpp_kl': float(row['bpp_kl']),
        'psnr': float(row['psnr']),
        'ms_ssim': float(row['ms_ssim']),
        'lpips': float(row['lpips']),
    } for row in vae_rows]

    original = load_test_images(args.eval_limit, args.img_size, args.batch_size, args.data_root)
    lpips_fn = lpips.LPIPS(net='alex').to(device)

    baseline_rows = []
    with torch.inference_mode():
        for codec in ['JPEG', 'WEBP']:
            for quality in args.qualities:
                started = time.time()
                bpps, decoded = encode_decode(original, codec, quality, args.img_size)
                metrics = quality_metrics(original, decoded, lpips_fn, args.batch_size)
                row = {
                    'codec': codec,
                    'quality': quality,
                    'bpp': float(bpps.mean()),
                    'psnr': metrics['psnr'],
                    'ms_ssim': metrics['ms_ssim'],
                    'lpips': metrics['lpips'],
                    'seconds': time.time() - started,
                }
                baseline_rows.append(row)
                print(
                    f"[OK] {codec} q={quality}: bpp={row['bpp']:.4f} "
                    f"psnr={row['psnr']:.2f} ms_ssim={row['ms_ssim']:.4f} lpips={row['lpips']:.4f}",
                    flush=True,
                )
                del decoded

    bd_rate = bd_rate_table(vae_rows, baseline_rows)
    with open(out_dir / 'baseline_summary.json', 'w', encoding='utf-8') as f:
        json.dump(baseline_rows, f, indent=2)
    with open(out_dir / 'baseline_summary.csv', 'w', newline='', encoding='utf-8') as f:
        fields = ['codec', 'quality', 'bpp', 'psnr', 'ms_ssim', 'lpips', 'seconds']
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(baseline_rows)
    with open(out_dir / 'bd_rate.json', 'w', encoding='utf-8') as f:
        json.dump({
            'method': 'mean matched BPP over 9 evenly spaced targets in overlapping quality range',
            'vae_summary': str(vae_summary_path),
            'eval_limit': len(original),
            'results': bd_rate,
        }, f, indent=2)
    plot_curves(vae_rows, baseline_rows, out_dir / 'baseline_curves.png')
    print(f"[OK] baseline summary saved to {out_dir / 'baseline_summary.json'}")
    print(f"[OK] BD-rate saved to {out_dir / 'bd_rate.json'}")
    print(f"[OK] baseline plot saved to {out_dir / 'baseline_curves.png'}")


if __name__ == '__main__':
    main()
