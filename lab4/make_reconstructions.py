import sys
import argparse
from pathlib import Path

import torch
from torchvision.utils import save_image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_vae import ConvVAE, device, get_celeba_loaders
from codec import coded_metrics


def resolve_path(path):
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = SCRIPT_DIR / path
    return path.resolve()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='results/lambda_0.04.pt')
    parser.add_argument('--out', default='results/reconstructions.png')
    parser.add_argument('--limit', type=int, default=8)
    parser.add_argument('--img-size', type=int, default=128)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--data-root', default=None)
    parser.add_argument('--latent-step', type=float, default=1.0)
    parser.add_argument('--max-symbol', type=int, default=8)
    parser.add_argument('--prior-sigma', type=float, default=0.5)
    parser.add_argument('--codec-verify', type=int, default=4)
    args = parser.parse_args()

    checkpoint_path = resolve_path(args.checkpoint)
    out_path = resolve_path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    _, _, test_loader = get_celeba_loaders(
        batch_size=args.batch_size,
        img_size=args.img_size,
        data_root=args.data_root,
    )
    count = min(args.limit, len(test_loader.dataset))
    original = torch.stack([test_loader.dataset[i][0] for i in range(count)]).to(device)

    model = ConvVAE(
        latent_dim=128,
        channels=[32, 64, 128, 256],
        upsample_method='transposed',
    ).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    with torch.inference_mode():
        bpp, decoded, clipped = coded_metrics(
            model,
            original,
            step=args.latent_step,
            max_symbol=args.max_symbol,
            sigma=args.prior_sigma,
            verify=args.codec_verify,
        )
    save_image(torch.cat([original.cpu(), decoded.cpu()], dim=0), out_path, nrow=count)
    print(f'[OK] saved {out_path}')
    print(f'[OK] bpp={bpp.mean():.4f} clipped_symbols={clipped}')


if __name__ == '__main__':
    main()
