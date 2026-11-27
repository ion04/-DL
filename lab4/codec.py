import numpy as np
import torch
import constriction

HEADER_BYTES = 4


@torch.no_grad()
def quantize_latent(z, step=1.0, max_symbol=8):
    q = torch.round(z.float() / float(step)).clamp(-int(max_symbol), int(max_symbol))
    return q.to(torch.int16)


@torch.no_grad()
def dequantize_latent(q, step=1.0):
    return q.float() * float(step)


def _family(max_symbol):
    return constriction.stream.model.QuantizedGaussian(-int(max_symbol), int(max_symbol))


def compress_latent(q, max_symbol=8, sigma=1.0):
    symbols = q.detach().cpu().numpy().astype(np.int32).ravel()
    size = symbols.size
    mu = np.zeros(size, dtype=np.float64)
    scale = np.full(size, float(sigma), dtype=np.float64)
    coder = constriction.stream.stack.AnsCoder()
    coder.encode_reverse(symbols, _family(max_symbol), mu, scale)
    words = np.asarray(coder.get_compressed(), dtype='<u4')
    return words.tobytes()


def decompress_latent(blob, shape, max_symbol=8, sigma=1.0):
    words = np.frombuffer(blob, dtype='<u4')
    coder = constriction.stream.stack.AnsCoder(words)
    size = int(np.prod(shape))
    mu = np.zeros(size, dtype=np.float64)
    scale = np.full(size, float(sigma), dtype=np.float64)
    symbols = coder.decode(_family(max_symbol), mu, scale)
    return torch.from_numpy(symbols.astype(np.int16)).reshape(shape)


@torch.no_grad()
def coded_metrics(model, x, step=1.0, max_symbol=8, sigma=1.0, verify=4):
    mu, _ = model.encoder(x)
    q = quantize_latent(mu, step, max_symbol)
    blobs = [compress_latent(q[i], max_symbol, sigma) for i in range(q.shape[0])]
    for i in range(min(int(verify), len(blobs))):
        q_dec = decompress_latent(blobs[i], tuple(q.shape[1:]), max_symbol, sigma)
        if not torch.equal(q[i].cpu(), q_dec):
            raise RuntimeError('ANS round-trip mismatch')
    z_q = dequantize_latent(q, step)
    x_recon = model.decode(z_q).clamp(0.0, 1.0)
    h, w = x.shape[-2:]
    bpp = np.array([(len(blob) + HEADER_BYTES) * 8 for blob in blobs], dtype=np.float64) / (h * w)
    clipped = int((torch.round(mu.float() / float(step)).abs() > int(max_symbol)).sum().item())
    return bpp, x_recon, clipped
