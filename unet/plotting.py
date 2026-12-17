"""Figures for U-Net training and evaluation.

All functions save a PNG and close the figure, so they work in scripts
without a display. (Import this module before pyplot elsewhere.)
"""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from twinlitho.config import PITCH, SIZE
from unet.encoding import dose_to_rgb_numpy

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
