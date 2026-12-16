"""Figures for U-Net training/evaluation and Bayesian optimisation results.

All functions save a PNG and close the figure, so they work in scripts
without a display. (Import this module before pyplot elsewhere.)
"""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from config import PITCH, SIZE
from encoding import dose_to_rgb_numpy, exposure_to_rgb_numpy

EXTENT = (0, SIZE * PITCH, 0, SIZE * PITCH)   # nm


def _show(ax, image, title, cmap=None):
    ax.imshow(image, extent=EXTENT, origin='lower', cmap=cmap, vmin=0, vmax=1,
              interpolation='nearest')
    ax.set(title=title, xlabel='x (nm)', ylabel='y (nm)')


def plot_training_curves(history, path):
    """Loss and validation IoU/Dice per epoch."""
    epochs = np.arange(1, len(history['train_loss']) + 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    a.plot(epochs, history['train_loss'], label='train')
    a.plot(epochs, history['val_loss'], label='validation')
    a.set(xlabel='Epoch', ylabel='Loss (BCE + dice_weight × Dice)', yscale='log', title='Loss')
    a.legend()
    b.plot(epochs, history['val_soft_iou'], label='validation soft IoU')
    b.plot(epochs, history['val_hard_iou'], label='validation hard IoU (0.5 threshold)')
    b.set(xlabel='Epoch', ylabel='Score', title='Validation metrics')
    b.legend()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_examples(doses, truths, preds, ious, titles, path):
    """Rows of: RGB dose map (U-Net input) | physics soft map | U-Net soft map | |error|."""
    n = len(doses)
    fig, axes = plt.subplots(n, 4, figsize=(13, 3.4 * n), constrained_layout=True, squeeze=False)
    for row, (d, m, p, iou, t) in enumerate(zip(doses, truths, preds, ious, titles)):
        axes[row, 0].imshow(dose_to_rgb_numpy(d), extent=EXTENT, origin='lower', interpolation='nearest')
        axes[row, 0].set(title=f'Dose map (RGB input)\n{t}', xlabel='x (nm)', ylabel='y (nm)')
        _show(axes[row, 1], m, 'Physics\nsoft developed map', 'gray')
        _show(axes[row, 2], p, f'U-Net soft map\nsoft IoU {iou:.3f}', 'gray')
        im = axes[row, 3].imshow(np.abs(p - m), extent=EXTENT, origin='lower', cmap='magma',
                                 vmin=0, vmax=0.2, interpolation='nearest')
        axes[row, 3].set(title='|U-Net − physics|\n(clipped at 0.2)', xlabel='x (nm)', ylabel='y (nm)')
        fig.colorbar(im, ax=axes[row, 3], shrink=0.8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_iou_histograms(per_split_iou, path):
    """Distribution of per-sample IoU for each evaluated split."""
    fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
    bins = np.linspace(0, 1, 41)
    for split, iou in per_split_iou.items():
        ax.hist(iou, bins=bins, alpha=0.6, label=f'{split} (mean {np.mean(iou):.3f})')
    ax.set(xlabel='Soft IoU (U-Net vs physics soft map)', ylabel='Samples', yscale='log')
    ax.legend()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_bo_convergence(history, path):
    """Observed objective, best-so-far, and the surrogate's mean +/- std at each pick."""
    it = np.arange(1, len(history['f_obs']) + 1)
    f_obs = np.array(history['f_obs'])
    mu, sd = np.array(history['f_mean']), np.array(history['f_std'])
    n_init = history['n_init']
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    a.plot(it, f_obs, 'o', ms=4, label='observed (physics)')
    a.plot(it, np.minimum.accumulate(f_obs), '-', lw=2, label='best so far')
    a.errorbar(it, mu, yerr=sd, fmt='none', ecolor='gray', alpha=0.6, label='U-Net mean ± std')
    a.axvline(n_init + 0.5, ls='--', c='k', lw=1)
    a.text(n_init + 0.7, a.get_ylim()[1] * 0.95, 'EI iterations', va='top')
    a.set(xlabel='Evaluation', ylabel='1 − soft IoU (mean over process variation)', title='Convergence')
    a.legend()
    b.semilogy(it[n_init:], np.maximum(history['ei'][n_init:], 1e-12), 'o-', ms=3)
    b.set(xlabel='Evaluation', ylabel='Max expected improvement', title='Acquisition value')
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_bo_result(target, panels, path):
    """Target followed by (dose map, exposure, developed) columns for named settings.

    panels: list of dicts with keys title, dose, exposure, developed (soft map), iou (soft IoU).
    """
    n = len(panels)
    fig, axes = plt.subplots(3, n + 1, figsize=(3.4 * (n + 1), 9.6), constrained_layout=True)
    _show(axes[0, 0], target, 'Target mask', 'gray')
    axes[1, 0].axis('off')
    axes[2, 0].axis('off')
    for j, p in enumerate(panels, start=1):
        axes[0, j].imshow(dose_to_rgb_numpy(p['dose']), extent=EXTENT, origin='lower')
        axes[0, j].set(title=f"{p['title']}\ndose map (0 to 4)", xlabel='x (nm)', ylabel='y (nm)')
        axes[1, j].imshow(exposure_to_rgb_numpy(p['exposure']), extent=EXTENT, origin='lower')
        axes[1, j].set(title='exposure (RGB)', xlabel='x (nm)', ylabel='y (nm)')
        _show(axes[2, j], p['developed'], f"soft developed | soft IoU {p['iou']:.3f}", 'gray')
    fig.savefig(path, dpi=120)
    plt.close(fig)
