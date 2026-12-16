"""Build the compact report figures from the saved unet_bo results.

Run from anywhere with the twinlitho environment:
    python report/make_figures.py
Writes report/figures/fig_unet_examples.png and report/figures/fig_twin.png.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'unet_bo'))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import DEFAULT_CHECKPOINT, DEFAULT_SPLIT_SIZES, DOSE_CAP, PITCH, RESULTS_DIR, SIZE
from dataset import CONTRAST_COL, load_or_generate
from encoding import exposure_to_rgb_numpy, make_unet_input
from physics import default_device
from twinlitho_sim import Process, TwinLitho
from unet import load_unet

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
    """One test (rings) and one unseen (bowtie) sample: exposure | physics | U-Net | error."""
    device = default_device()
    model, _ = load_unet(DEFAULT_CHECKPOINT, device)
    rows = []
    for split, family in (('test', 'rings'), ('unseen', 'bowtie')):
        d = load_or_generate(split, DEFAULT_SPLIT_SIZES[split])
        # A representative sample: its developed pattern resembles the layout (IoU > 0.8).
        hard, tgt = d['mask'] > 0, d['target'] > 0
        layout_iou = (hard & tgt).sum((1, 2)) / np.maximum((hard | tgt).sum((1, 2)), 1)
        ok = np.flatnonzero((d['families'] == family) & (layout_iou > 0.8))
        i = int(ok[0])
        x = make_unet_input(torch.from_numpy(d['exposure'][i:i + 1]), d['params'][i:i + 1, CONTRAST_COL])
        with torch.no_grad():
            pred = torch.sigmoid(model(x.to(device)).float())[0, 0].cpu().numpy()
        rows.append((split, family, d['exposure'][i], d['soft'][i], pred, d['params'][i]))

    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.55), constrained_layout=True)
    for r, (split, family, e, truth, pred, p) in enumerate(rows):
        axes[r, 0].imshow(exposure_to_rgb_numpy(e), extent=EXTENT, origin='lower')
        axes[r, 0].set_title(f'{split}: {family}, dose {p[0]:.1f}, $\\gamma$ {p[CONTRAST_COL]:.0f}\nexposure (RGB input)')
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
    """Row 1: BO-optimised dose map per target; row 2: digital-twin hard pattern with IoU."""
    summary = json.loads((RESULTS_DIR / 'bo_notebook' / 'summary.json').read_text())['cases']
    maps = np.load(RESULTS_DIR / 'bo_notebook' / 'best_dose_maps.npz')
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.5), constrained_layout=True)
    for j, (family, case) in enumerate(summary.items()):
        p, target, dose_map = case['best_params'], maps[f'{family}_target'], maps[f'{family}_dose_map']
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
        axes[0, j].set_title(f'{family}{unseen}: BO dose map\ndose {p["dose"]:.2f}')
        axes[1, j].imshow(rgb, extent=EXTENT, origin='lower', interpolation='nearest')
        tw = case['digital_twin_best']
        axes[1, j].set_title(f'twin pattern: IoU {tw["IoU"]:.3f}\n'
                             f'(notebook setting {case["digital_twin_nominal"]["IoU"]:.2f})')
        for ax in axes[:, j]:
            _clean(ax)
    fig.colorbar(im, ax=axes[0, :], shrink=0.85, label='dose')
    fig.savefig(OUT / 'fig_twin.png', dpi=220)
    plt.close(fig)


if __name__ == '__main__':
    unet_examples()
    twin_check()
    print('figures written to', OUT)
