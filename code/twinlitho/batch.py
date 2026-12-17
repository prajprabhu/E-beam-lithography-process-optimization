"""Batched, GPU-capable version of the TwinLitho forward model.

Computes exposure = gain * shift(PSF * dose_map, dx, dy) for a whole batch of
(dose map, parameter-set) pairs at once. It reproduces
`twinlitho.sim.TwinLitho.forward` exactly (same truncated Gaussian kernels,
zero padding, axis order and integer shift); run this file to check:

    python -m twinlitho.batch      # from the code/ folder
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from twinlitho.config import DOSE_CAP, PITCH, THRESHOLD


def default_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _gaussian_kernels(sigma_px):
    """Batch of 1-D Gaussian kernels, zero-padded to a common length.

    Matches twinlitho.sim.gaussian: each kernel is truncated at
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
    """Vectorised TwinLitho forward model for arbitrary (non-uniform) dose maps.

    Process parameters are passed as a dict of (B,) arrays with keys
    core, halo, fraction, gain, dx, dy (and optionally contrast for
    develop_soft); see design_space.PROCESS_NAMES.
    """

    def __init__(self, device=None, dtype=torch.float64, chunk=1024):
        self.device = torch.device(device) if device else default_device()
        self.dtype = dtype      # float64 so thresholding at exposure = 1 matches NumPy
        self.chunk = chunk      # limits GPU memory for large batches

    def _t(self, a):
        # Copy: the input may be a read-only NumPy view.
        return torch.as_tensor(np.array(a, dtype=float), device=self.device, dtype=self.dtype)

    @torch.no_grad()
    def exposure(self, dose_maps, params):
        """Exposure maps (B, H, W) as a torch tensor on self.device.

        dose_maps: (B, H, W) doses (clipped to [0, DOSE_CAP]), or one (H, W)
        map shared by all B parameter sets.
        """
        n = len(np.atleast_1d(params['core']))
        dose_maps = np.asarray(dose_maps, dtype=float)
        if dose_maps.ndim == 2:
            dose_maps = np.broadcast_to(dose_maps, (n,) + dose_maps.shape)
        out = []
        for s in range(0, n, self.chunk):
            sl = slice(s, s + self.chunk)
            out.append(self._exposure_chunk(dose_maps[sl], {k: np.atleast_1d(v)[sl] for k, v in params.items()}))
        return torch.cat(out)

    def _exposure_chunk(self, dose_maps, p):
        dose_map = self._t(dose_maps).clamp(0, DOSE_CAP)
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

        The soft map crosses 0.5 exactly where exposure = 1, so thresholding it
        at 0.5 gives the hard mask whatever the contrast.
        """
        c = self._t(contrast).to(exposure.dtype)[:, None, None]
        return torch.sigmoid(c * (exposure - THRESHOLD))


def _self_test(n=64, seed=0):
    """Compare against the reference NumPy simulator on random non-uniform dose maps."""
    from bo.design_space import process_dict, random_dose_map, sample_generator, sample_process
    from twinlitho.sim import Process, TwinLitho, geometry

    rng = np.random.default_rng(seed)
    process = sample_process(n, rng)
    gen = sample_generator(n, rng)
    families = ['lines', 'dots', 'rings', 'bowtie']
    targets = [geometry(families[i % 4], i) for i in range(n)]
    doses = np.stack([random_dose_map(t, rng, *g) for t, g in zip(targets, gen)])
    p = process_dict(process)
    fast = BatchSimulator().exposure(doses, p).cpu().numpy()
    worst, mismatched = 0.0, 0
    for i in range(n):
        proc = Process(pitch=PITCH, core=p['core'][i], halo=p['halo'][i], fraction=p['fraction'][i],
                       gain=p['gain'][i], dx=int(p['dx'][i]), dy=int(p['dy'][i]))
        ref = TwinLitho(proc).forward(doses[i])
        worst = max(worst, float(np.abs(ref - fast[i]).max()))
        mismatched += int(((ref >= THRESHOLD) != (fast[i] >= THRESHOLD)).sum())
    print(f'max |exposure difference| = {worst:.2e}; mismatched mask pixels = {mismatched}')
    assert worst < 1e-9, 'batched simulator disagrees with reference'


if __name__ == '__main__':
    _self_test()
