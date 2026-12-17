"""Figures for Bayesian optimisation results.

All functions save a PNG and close the figure, so they work in scripts
without a display. (Import this module before pyplot elsewhere.)
"""
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from twinlitho.config import PITCH, SIZE
from unet.encoding import dose_to_rgb_numpy, exposure_to_rgb_numpy

EXTENT = (0, SIZE * PITCH, 0, SIZE * PITCH)   # nm


def _show(ax, image, title, cmap=None):
    ax.imshow(image, extent=EXTENT, origin='lower', cmap=cmap, vmin=0, vmax=1,
              interpolation='nearest')
    ax.set(title=title, xlabel='x (nm)', ylabel='y (nm)')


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
