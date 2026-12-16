"""Batched, GPU-capable version of the TwinLitho forward model.

Computes exposure = gain * shift(PSF * (dose * target), dx, dy) for a whole
batch of (target, parameter-set) pairs at once. It reproduces
`twinlitho_sim.TwinLitho.forward` exactly (same truncated Gaussian kernels,
zero padding, axis order and integer shift); run this file to check:

    python physics.py
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from config import DOSE_CAP, PITCH, THRESHOLD


def default_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _gaussian_kernels(sigma_px):
    """Batch of 1-D Gaussian kernels, zero-padded to a common length.

    Matches twinlitho_sim.gaussian: each kernel is truncated at
    ceil(4 * sigma) and normalised to unit sum.  sigma_px: (B,) -> (B, K).
    """
    radii = torch.ceil(4 * sigma_px)                       # per-sample radius
    r_max = int(radii.max().item())
    x = torch.arange(-r_max, r_max + 1, device=sigma_px.device, dtype=sigma_px.dtype)
    w = torch.exp(-0.5 * (x[None, :] / sigma_px[:, None]) ** 2)
    w = w * (x[None, :].abs() <= radii[:, None])           # per-sample truncation
    return w / w.sum(dim=1, keepdim=True)


def _separable_blur(img, kernels):
    """Convolve each image with its own separable kernel, zero boundary.

    img: (B, H, W); kernels: (B, K) with K odd. Uses grouped convolution so
    every image in the batch gets a different kernel in a single call.
    """
    b, _, _ = img.shape
    k = kernels.shape[1]
    r = k // 2
    x = img.unsqueeze(0)                                                  # (1, B, H, W)
    x = F.conv2d(x, kernels.view(b, 1, k, 1), padding=(r, 0), groups=b)   # along axis 0
    x = F.conv2d(x, kernels.view(b, 1, 1, k), padding=(0, r), groups=b)   # along axis 1
    return x[0]


def _shift(a, dx, dy):
    """Per-sample integer translation with zeros entering: out[y, x] = a[y-dy, x-dx]."""
    b, h, w = a.shape
    ys = torch.arange(h, device=a.device)[None, :] - dy[:, None]          # (B, H)
    xs = torch.arange(w, device=a.device)[None, :] - dx[:, None]          # (B, W)
    valid = ((ys >= 0) & (ys < h))[:, :, None] & ((xs >= 0) & (xs < w))[:, None, :]
    batch = torch.arange(b, device=a.device)[:, None, None]
    out = a[batch, ys.clamp(0, h - 1)[:, :, None], xs.clamp(0, w - 1)[:, None, :]]
    return out * valid


class BatchSimulator:
    """Vectorised TwinLitho forward model.

    Parameters are passed as a dict of (B,) arrays with keys
    dose, core, halo, fraction, gain, dx, dy (see design_space.PARAM_NAMES).
    """

    def __init__(self, device=None, dtype=torch.float64, chunk=1024):
        self.device = torch.device(device) if device else default_device()
        self.dtype = dtype      # float64 so thresholding at exposure = 1 matches NumPy
        self.chunk = chunk      # limits GPU memory for large batches

    def _t(self, a):
        return torch.as_tensor(np.array(a, dtype=float), device=self.device, dtype=self.dtype)  # copy: input may be read-only

    @torch.no_grad()
    def exposure(self, targets, params):
        """Exposure maps, shape (B, H, W), as a torch tensor on self.device.

        targets: (B, H, W) binary layouts, or one (H, W) layout shared by all B.
        """
        n = len(np.atleast_1d(params['dose']))
        targets = np.asarray(targets, dtype=float)
        if targets.ndim == 2:
            targets = np.broadcast_to(targets, (n,) + targets.shape)
        out = []
        for s in range(0, n, self.chunk):
            sl = slice(s, s + self.chunk)
            out.append(self._exposure_chunk(targets[sl], {k: np.atleast_1d(v)[sl] for k, v in params.items()}))
        return torch.cat(out)

    def _exposure_chunk(self, targets, p):
        dose = self._t(p['dose']).clamp(0, DOSE_CAP)
        dose_map = dose[:, None, None] * self._t(targets)                 # uniform dose pattern
        core = _separable_blur(dose_map, _gaussian_kernels(self._t(p['core']) / PITCH))
        halo = _separable_blur(dose_map, _gaussian_kernels(self._t(p['halo']) / PITCH))
        f = self._t(p['fraction'])[:, None, None]
        blurred = (1 - f) * core + f * halo
        dx = torch.as_tensor(np.round(p['dx']).astype(np.int64), device=self.device)
        dy = torch.as_tensor(np.round(p['dy']).astype(np.int64), device=self.device)
        return self._t(p['gain'])[:, None, None] * _shift(blurred, dx, dy)

    @staticmethod
    def develop(exposure):
        """Hard development: exposed (True) where exposure >= threshold."""
        return exposure >= THRESHOLD

    def develop_soft(self, exposure, contrast):
        """Soft development, as TwinLitho.develop: expit(contrast * (exposure - 1)).

        contrast: (B,) array, one value per exposure map. The soft map crosses
        0.5 exactly where exposure = 1, so thresholding it at 0.5 gives the
        hard mask whatever the contrast.
        """
        c = self._t(contrast).to(exposure.dtype)[:, None, None]
        return torch.sigmoid(c * (exposure - THRESHOLD))


def _self_test(n=64, seed=0):
    """Compare against the reference NumPy simulator on random parameter sets."""
    from design_space import matrix_to_dict, sample_full
    from twinlitho_sim import Process, TwinLitho, geometry

    rng = np.random.default_rng(seed)
    params = matrix_to_dict(sample_full(n, rng))
    families = ['lines', 'dots', 'rings', 'bowtie']
    targets = np.stack([geometry(families[i % 4], i) for i in range(n)])
    fast = BatchSimulator().exposure(targets, params).cpu().numpy()
    worst, mismatched = 0.0, 0
    for i in range(n):
        proc = Process(pitch=PITCH, core=params['core'][i], halo=params['halo'][i],
                       fraction=params['fraction'][i], gain=params['gain'][i],
                       dx=int(params['dx'][i]), dy=int(params['dy'][i]))
        ref = TwinLitho(proc).forward(params['dose'][i] * targets[i])
        worst = max(worst, float(np.abs(ref - fast[i]).max()))
        mismatched += int(((ref >= THRESHOLD) != (fast[i] >= THRESHOLD)).sum())
    print(f'max |exposure difference| = {worst:.2e}; mismatched mask pixels = {mismatched}')
    assert worst < 1e-9, 'batched simulator disagrees with reference'


if __name__ == '__main__':
    _self_test()
