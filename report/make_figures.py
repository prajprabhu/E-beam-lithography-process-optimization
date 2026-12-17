"""Build the compact report figures from the saved BO results (results/) and the U-Net modules.

Run from anywhere with the twinlitho environment:
    python report/make_figures.py
Writes report/figures/fig_twin_steps.png, fig_unet_examples.png and fig_twin.png.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset.config import DEFAULT_SPLIT_SIZES
from twinlitho.config import DOSE_CAP, PITCH, RESULTS_DIR, SIZE
from unet.config import DEFAULT_CHECKPOINT
from dataset.synthetic import CONTRAST_COL, load_or_generate
from unet.encoding import dose_to_rgb_numpy
from twinlitho.batch import default_device
from twinlitho.sim import Process, TwinLitho
from unet.model import load_unet

OUT = ROOT / 'report' / 'figures'
OUT.mkdir(parents=True, exist_ok=True)
EXTENT = (0, SIZE * PITCH, 0, SIZE * PITCH)
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 8})


def soft_iou(a, b):
    den = np.maximum(a, b).sum()
    return float(np.minimum(a, b).sum() / den) if den > 0 else 1.0


def _clean(ax):
    ax.set_xticks([0, 20, 40]); ax.set_yticks([0, 20, 40])
    ax.tick_params(labelsize=6, length=2)


def unet_examples():
    """One test (rings) and one unseen (bowtie) sample with a non-uniform dose map:
    dose map (RGB input) | twin soft map | U-Net | error."""
    device = default_device()
    model, _ = load_unet(DEFAULT_CHECKPOINT, device)
    rows = []
    for split, family in (('test', 'rings'), ('unseen', 'bowtie')):
        d = load_or_generate(split, DEFAULT_SPLIT_SIZES[split])
        # A representative sample: a non-uniform dose map (random share >= 0.5) whose
        # developed pattern still resembles the layout (IoU > 0.6).
        hard, tgt = d['mask'] > 0, d['target'] > 0
        layout_iou = (hard & tgt).sum((1, 2)) / np.maximum((hard | tgt).sum((1, 2)), 1)
        ok = np.flatnonzero((d['families'] == family) & (d['generator'][:, 1] >= 0.5) & (layout_iou > 0.6))
        i = int(ok[0])
        with torch.no_grad():
            logits = model(torch.from_numpy(d['dose'][i:i + 1]).to(device),
                           torch.from_numpy(d['process'][i:i + 1]).float().to(device))
        pred = torch.sigmoid(logits.float())[0, 0].cpu().numpy()
        rows.append((split, family, d['dose'][i], d['target'][i], d['soft'][i], pred, d['process'][i]))

    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.55), constrained_layout=True)
    for r, (split, family, dose, tgt, truth, pred, p) in enumerate(rows):
        axes[r, 0].imshow(dose_to_rgb_numpy(dose), extent=EXTENT, origin='lower', interpolation='nearest')
        axes[r, 0].set_title(f'{split} {family}: dose map\n'
                             f'mean dose {dose[tgt > 0].mean():.1f}, $\\gamma$ {p[CONTRAST_COL]:.0f}')
        axes[r, 1].imshow(truth, extent=EXTENT, origin='lower', cmap='gray', vmin=0, vmax=1)
        axes[r, 1].set_title('digital twin\nsoft developed map')
        axes[r, 2].imshow(pred, extent=EXTENT, origin='lower', cmap='gray', vmin=0, vmax=1)
        axes[r, 2].set_title(f'U-Net prediction\nsoft IoU {soft_iou(pred, truth):.3f}')
        im = axes[r, 3].imshow(np.abs(pred - truth), extent=EXTENT, origin='lower', cmap='magma', vmin=0, vmax=0.2)
        axes[r, 3].set_title('|U-Net − twin|')
        fig.colorbar(im, ax=axes[r, 3], shrink=0.85)
        for ax in axes[r]:
            _clean(ax)
    fig.savefig(OUT / 'fig_unet_examples.png', dpi=220)
    plt.close(fig)


def twin_check():
    """Row 1: BO-optimised non-uniform dose map per target; row 2: digital-twin hard pattern with IoU."""
    summary = json.loads((RESULTS_DIR / 'bo_notebook' / 'summary.json').read_text())['cases']
    maps = np.load(RESULTS_DIR / 'bo_notebook' / 'best_dose_maps.npz')
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.5), constrained_layout=True)
    for j, (family, case) in enumerate(summary.items()):
        p, target, dose_map = case['best_process'], maps[f'{family}_target'], maps[f'{family}_dose_map']
        twin = TwinLitho(Process(pitch=PITCH, core=p['core'], halo=p['halo'], fraction=p['fraction'],
                                 gain=p['gain'], contrast=p['contrast'], dx=p['dx'], dy=p['dy'], cap=DOSE_CAP))
        hard = twin.forward(dose_map) >= 1
        # Colour the developed pattern: white = correct, red = extra, blue = missing.
        rgb = np.zeros(target.shape + (3,))
        rgb[hard & (target > 0)] = 1
        rgb[hard & (target == 0)] = (1, 0.25, 0.25)
        rgb[~hard & (target > 0)] = (0.3, 0.55, 1)
        im = axes[0, j].imshow(dose_map, extent=EXTENT, origin='lower', cmap='magma', vmin=0, vmax=DOSE_CAP)
        unseen = ' (unseen)' if family == 'bowtie' else ''
        axes[0, j].set_title(f'{family}{unseen}: BO dose map\nmean dose {case["dose_on_target"]["mean"]:.2f}')
        axes[1, j].imshow(rgb, extent=EXTENT, origin='lower', interpolation='nearest')
        tw = case['digital_twin_best']
        axes[1, j].set_title(f'twin pattern: IoU {tw["IoU"]:.3f}\n'
                             f'(notebook setting {case["digital_twin_nominal"]["IoU"]:.2f})')
        for ax in axes[:, j]:
            _clean(ax)
    fig.colorbar(im, ax=axes[0, :], shrink=0.85, label='dose')
    fig.savefig(OUT / 'fig_twin.png', dpi=220)
    plt.close(fig)


def twin_steps():
    """Digital twin, step by step (Expose -> Scatter -> Develop) for five dose maps on the bowtie target.

    Rows: two uniform doses and three non-uniform maps (smoothed random, per-pixel random, BO optimum).
    Columns: dose D | K*D (scatter) | E = g Shift(K*D) | soft map expit(gamma (E-1)) | hard map E >= 1 vs target.
    Rows 1-4 use the notebook process (SEM PMMA/Si, drift (2, -1) px); row 5 uses its BO process.
    """
    from bo.design_space import NOMINAL_PROCESS, PROCESS_NAMES, random_dose_map
    from twinlitho.sim import geometry, metrics, shift

    target = geometry('bowtie', 2026, SIZE, PITCH).astype(float)
    rng = np.random.default_rng(3)
    maps = np.load(RESULTS_DIR / 'bo_notebook' / 'best_dose_maps.npz')
    nominal = dict(zip(PROCESS_NAMES, NOMINAL_PROCESS))
    rows = [('uniform $D=1.6$\n(notebook)', 1.6 * target, nominal),
            ('uniform $D=2.8$', 2.8 * target, nominal),
            ('smoothed random', random_dose_map(target, rng, 2.4, 0.7, 2.0), nominal),
            ('per-pixel random', random_dose_map(target, rng, 2.4, 1.0, 0.0), nominal),
            ('BO optimum $D^*$\n(BO process)', maps['bowtie_dose_map'],
             dict(zip(PROCESS_NAMES, maps['bowtie_process'])))]

    ys, xs = np.nonzero(target)                                   # crop to the bowtie + 3 nm margin
    m = int(3 / PITCH)
    r0, r1, c0, c1 = max(ys.min() - m, 0), min(ys.max() + m + 1, SIZE), max(xs.min() - m, 0), min(xs.max() + m + 1, SIZE)
    ext = (c0 * PITCH, c1 * PITCH, r0 * PITCH, r1 * PITCH)
    crop = (slice(r0, r1), slice(c0, c1))

    # Manual layout: 5 x 5 panels with the crop aspect, horizontal colour bars below the grid.
    aspect = (r1 - r0) / (c1 - c0)
    fw, left, right, gap = 7.0, 0.30, 0.04, 0.035                     # inches
    pw = (fw - left - right - 4 * gap) / 5
    ph = pw * aspect
    top, bottom, cbar = 0.20, 0.50, 0.07
    fh = top + len(rows) * ph + (len(rows) - 1) * gap + bottom
    fig = plt.figure(figsize=(fw, fh))
    axes = np.empty((len(rows), 5), dtype=object)
    for r in range(len(rows)):
        for c in range(5):
            x0 = left + c * (pw + gap)
            y0 = fh - top - (r + 1) * ph - r * gap
            axes[r, c] = fig.add_axes((x0 / fw, y0 / fh, pw / fw, ph / fh))
    cax = {0: fig.add_axes((left / fw, 0.27 / fh, pw / fw, cbar / fh)),
           2: fig.add_axes(((left + pw + gap + 0.12) / fw, 0.27 / fh, (2 * pw + gap - 0.12) / fw, cbar / fh))}
    heads = ['1 Expose: dose $D$', '2 Scatter: $K*D$', '2 + drift, gain: $E$',
             '3 Develop: soft $\\hat P$', '3 Develop: $E\\geq1$']
    for r, (label, dose, p) in enumerate(rows):
        twin = TwinLitho(Process(pitch=PITCH, core=p['core'], halo=p['halo'], fraction=p['fraction'], gain=p['gain'],
                                 contrast=p['contrast'], dx=int(round(p['dx'])), dy=int(round(p['dy'])), cap=DOSE_CAP))
        blurred = twin.blur(dose)
        exposure = p['gain'] * shift(blurred, int(round(p['dx'])), int(round(p['dy'])))
        assert np.allclose(exposure, twin.forward(dose))
        soft, hard = twin.develop(exposure), exposure >= 1
        rgb = np.zeros(target.shape + (3,))
        rgb[hard & (target > 0)] = 1
        rgb[hard & (target == 0)] = (1, 0.25, 0.25)
        rgb[~hard & (target > 0)] = (0.3, 0.55, 1)
        on = dose[target > 0]
        sc = metrics(hard, target, PITCH)
        panels = [(dose, 'magma', 0, DOSE_CAP), (blurred, 'viridis', 0, 3), (exposure, 'viridis', 0, 3),
                  (soft, 'gray', 0, 1), (rgb, None, None, None)]
        for c, (img, cmap, lo, hi) in enumerate(panels):
            ax = axes[r, c]
            im = ax.imshow(img[crop], extent=ext, origin='lower', cmap=cmap, vmin=lo, vmax=hi, interpolation='nearest')
            if c in (1, 2):
                xx = (np.arange(c0, c1) + 0.5) * PITCH
                yy = (np.arange(r0, r1) + 0.5) * PITCH
                ax.contour(xx, yy, img[crop], levels=[1.0], colors='w', linewidths=0.6)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(heads[c], fontsize=7.5)
            if c == 0:
                ax.set_ylabel(label, fontsize=7)
                ax.text(0.02, 0.03, f'{on.mean():.2f}$\\pm${on.std():.2f}', transform=ax.transAxes,
                        color='w', fontsize=6, va='bottom')
            if c == 2:
                ax.text(0.02, 0.03, f'max {exposure.max():.2f}', transform=ax.transAxes, color='w', fontsize=6)
            if c == 4:
                ax.text(0.02, 0.03, f'IoU {sc["IoU"]:.3f}', transform=ax.transAxes, color='w', fontsize=6.5,
                        va='bottom')
            if r == len(rows) - 1 and c in (0, 2):
                cb = fig.colorbar(im, cax=cax[c], orientation='horizontal')
                cb.ax.tick_params(labelsize=6, length=2, pad=1)
                cb.set_label('dose $D$' if c == 0 else 'exposure (white contour: $E=1$)', fontsize=6.5, labelpad=1)
    fig.savefig(OUT / 'fig_twin_steps.png', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    twin_steps()
    unet_examples()
    twin_check()
    print('figures written to', OUT)
