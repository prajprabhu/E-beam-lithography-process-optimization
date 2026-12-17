"""Interactive dashboard for the U-Net-surrogate Bayesian optimisation (local web app, no extra packages).

    conda activate twinlitho
    cd code                          # or use launch_app.sh / launch_app.bat in the repository root
    python -m bo.app                 # then open http://localhost:8050 in a browser
    python -m bo.app --open          # and open it in the default browser
    python -m bo.app --port 8060     # other port; --host 0.0.0.0 to reach it from another machine

In the browser:
  * choose a target: a library layout (lines, dots, rings, bowtie + seed), a centred bowtie with a set
    tip gap (optionally with wings made of lines), or upload an image / .npy mask (resized to 80 x 80 px,
    0.5 nm per px, thresholded);
  * set the BO options and press Run. The page refreshes every second with
      - convergence: observed 1 - soft IoU (physics twin), best so far, U-Net mean +/- std; click a point
        to inspect that design,
      - acquisition maps for each EI iteration: the chosen dose map, d log EI / d dose per pixel (the
        direction gradient refinement pushes each pixel), EI over a 2-D slice of two process parameters
        (others held at the chosen design) and the candidate pool (mu vs sigma, coloured by EI),
      - the digital-twin check PNG (reference TwinLitho model) of the best or the selected design.
  * When a run ends, the PNGs, summary.json and the best dose map are saved to results/bo_app/<run>/,
    with the best design in the TwinLitho challenge JSON format in <run>/twinlitho_json/.

One BO run at a time; models are loaded once at start-up.
"""
import argparse
import base64
import json
import math
import re
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from urllib.parse import parse_qs, urlparse

import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure  # noqa: E402  (object API: thread-safe, no pyplot state)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from bo.bayes_opt import ImageBO, expected_improvement, expected_improvement_torch  # noqa: E402
from bo.config import (BO_LOCAL_DOSE_SIGMA, BO_LOCAL_PROCESS_SIGMA, BO_N_CANDIDATES, BO_N_INIT, BO_N_ITER,
                       BO_N_REFINE, BO_REFINE_LR, BO_REFINE_STEPS, BO_XI, N_PROCESS_SAMPLES)
from twinlitho.config import DOSE_CAP, PITCH, PROJECT_DIR, RESULTS_DIR, SIZE
from unet.config import DEFAULT_CHECKPOINT
from bo.design_space import (NOMINAL_DOSE, NOMINAL_PROCESS, PROCESS_NAMES, PROCESS_SPECS, SPEC_BY_NAME,
                             ProcessSpace, process_variation_offsets)
from twinlitho.batch import BatchSimulator, default_device  # noqa: E402
from unet.surrogate import PhysicsDevelopModel, RobustIoUObjective, UNetDevelopModel  # noqa: E402
from dataset.targets import LIBRARY_FAMILIES, bowtie_lines, library_target, target_from_upload  # noqa: E402
from twinlitho.export import export_twinlitho  # noqa: E402
from twinlitho.sim import Process, TwinLitho, metrics  # noqa: E402
from unet.model import load_unet  # noqa: E402

APP_DIR = RESULTS_DIR / 'bo_app'
MAX_UPLOAD = 20 * 2**20
EXTENT = (0, SIZE * PITCH, 0, SIZE * PITCH)
MODELS = {}          # filled in main(): unet, physics, checkpoint info


# ----------------------------------------------------------------------------------------------------
# Science helpers
# ----------------------------------------------------------------------------------------------------
def soft_iou(a, b):
    den = np.maximum(a, b).sum()
    return float(np.minimum(a, b).sum() / den) if den > 0 else 1.0


def twin_check(target, dose, process):
    """Run a design through the reference TwinLitho model and score it against the target."""
    p = dict(zip(PROCESS_NAMES, process))
    twin = TwinLitho(Process(pitch=PITCH, core=p['core'], halo=p['halo'], fraction=p['fraction'],
                             gain=p['gain'], contrast=p['contrast'], dx=int(round(p['dx'])),
                             dy=int(round(p['dy'])), cap=DOSE_CAP))
    dose = np.clip(np.asarray(dose, float), 0, DOSE_CAP)
    exposure = twin.forward(dose)
    hard = exposure >= 1.0
    soft = twin.develop(exposure)
    scores = metrics(hard, target, PITCH)
    scores['soft_IoU'] = soft_iou(soft, target)
    scores['extra_px'] = int(np.count_nonzero(hard & (target == 0)))
    scores['missing_px'] = int(np.count_nonzero(~hard & (target > 0)))
    unet = MODELS['unet'].developed(dose[None], np.asarray(process)[None])[0].cpu().numpy()
    scores['unet_vs_twin_softIoU'] = soft_iou(unet, soft)
    return {'dose': dose, 'exposure': exposure, 'hard': hard, 'soft': soft, 'unet': unet, 'scores': scores}


def ei_dose_gradient(surrogate, mask, dose, process, f_best, xi):
    """d log EI / d dose for one design, through the U-Net (zero off the target)."""
    dev = surrogate.model.device
    d = torch.tensor(np.asarray(dose, np.float32)[None], device=dev, requires_grad=True)
    p = torch.tensor(np.asarray(process, np.float32)[None], device=dev)
    m = torch.as_tensor(mask, device=dev)
    mu, sigma = surrogate.mu_sigma_torch(d * m, p)
    log_ei = torch.log(expected_improvement_torch(mu, sigma, f_best, xi) + 1e-12).sum()
    log_ei.backward()
    return (d.grad[0] * m).cpu().numpy()


def ei_process_slice(surrogate, dose, process, f_best, xi, axes, n=21, chunk=48):
    """log10 EI on a grid of two process parameters, the others held at `process`."""
    grids = []
    for name in axes:
        s = SPEC_BY_NAME[name]
        grids.append(np.arange(s.low, s.high + 1) if s.integer else np.linspace(s.low, s.high, n))
    gx, gy = grids
    xx, yy = np.meshgrid(gx, gy)
    procs = np.tile(np.asarray(process, float), (xx.size, 1))
    procs[:, PROCESS_NAMES.index(axes[0])] = xx.ravel()
    procs[:, PROCESS_NAMES.index(axes[1])] = yy.ravel()
    mus, sigmas = [], []
    for s in range(0, len(procs), chunk):
        p = procs[s:s + chunk]
        mu, sigma, _ = surrogate.evaluate(np.broadcast_to(dose, (len(p),) + dose.shape), p)
        mus.append(mu)
        sigmas.append(sigma)
    mu, sigma = np.concatenate(mus), np.concatenate(sigmas)
    ei = expected_improvement(mu, sigma, f_best, xi)
    return {'gx': gx, 'gy': gy, 'log_ei': np.log10(np.maximum(ei, 1e-12)).reshape(xx.shape),
            'mu': mu.reshape(xx.shape)}


# ----------------------------------------------------------------------------------------------------
# Session state (one BO run at a time)
# ----------------------------------------------------------------------------------------------------
class Session:
    def __init__(self):
        self.lock = threading.RLock()
        self.render_lock = threading.Lock()
        self.thread = None
        self.set_target(bowtie_lines(gap_nm=1.0, line_nm=1.0, space_nm=1.0),
                        'bowtie, 1 nm gap, wings of 1 nm lines / 1 nm spaces')

    def set_target(self, target, name):
        with self.lock:
            if self.thread is not None and self.thread.is_alive():
                raise RuntimeError('Stop the running BO before changing the target')
            if target.sum() == 0:
                raise ValueError('Target is empty: check the threshold / invert settings')
            self.target, self.target_name = np.asarray(target, float), name
            self.reset()

    def reset(self):
        self.status, self.error, self.stop_requested = 'idle', None, False
        self.bo = self.surrogate = self.settings = self.out_dir = None
        self.iters, self.log = [], []
        self.t0, self.t_end = None, None
        self.twin_cache, self.acq_cache = {}, {}

    def add_log(self, line):
        with self.lock:
            self.log.append(f'[{time.strftime("%H:%M:%S")}] {line}')
            self.log = self.log[-400:]

    # -- history snapshot (safe while the BO thread appends) --
    def history(self):
        if self.bo is None:
            return None
        h = self.bo.history
        n = len(h.refined)          # appended last in ImageBO._observe
        return {k: list(getattr(h, k)[:n]) for k in
                ('f_obs', 'f_obs_std', 'f_mean', 'f_std', 'phase', 'refined', 'ei', 'dose', 'process')} | {
                    'n': n, 'n_init': h.n_init}

    def twin(self, k):
        with self.lock:
            if k in self.twin_cache:
                return self.twin_cache[k]
        h = self.history()
        if h is None or not 0 <= k < h['n']:
            raise KeyError(k)
        tw = twin_check(self.target, h['dose'][k], h['process'][k])
        with self.lock:
            self.twin_cache[k] = tw
        return tw


S = Session()


def run_bo_thread(settings):
    try:
        target = S.target.copy()
        pspace = ProcessSpace(settings['fixed'])
        offsets = process_variation_offsets(settings['n_samples'], np.random.default_rng(settings['seed']),
                                            settings['tolerance_scale'])
        surrogate = RobustIoUObjective(MODELS['unet'], target, offsets)
        observer = RobustIoUObjective(MODELS['physics'] if settings['observer'] == 'physics' else MODELS['unet'],
                                      target, offsets)
        bo = ImageBO(target, pspace, surrogate, observer, n_init=settings['n_init'], n_iter=settings['n_iter'],
                     n_candidates=settings['n_candidates'], n_refine=settings['n_refine'],
                     refine_steps=settings['refine_steps'], refine_lr=BO_REFINE_LR,
                     local_dose_sigma=BO_LOCAL_DOSE_SIGMA, local_process_sigma=BO_LOCAL_PROCESS_SIGMA,
                     xi=settings['xi'], seed=settings['seed'])
        with S.lock:
            S.bo, S.surrogate, S.pspace, S.offsets = bo, surrogate, pspace, offsets
        S.add_log(f"Starting design: notebook setting + {settings['n_init'] - 1} Sobol designs "
                  f"({settings['observer']} observer, K = {settings['n_samples']} process samples)")

        def callback(stage, bo, info):
            h = bo.history
            if stage == 'init':
                S.add_log(f'Starting design done: {h.n_init} designs, best 1 - soft IoU {min(h.f_obs):.4f}')
            else:
                rec = {'iteration': info['iteration'], 'eval_index': len(h.f_obs) - 1,
                       'f_best': float(info['f_best']), 'chosen': int(info['chosen']),
                       'n_pool': int(info['n_pool']), 'refined': bool(info['refined']),
                       'mu': np.asarray(info['mu'], np.float32), 'sigma': np.asarray(info['sigma'], np.float32),
                       'ei': np.asarray(info['ei'], np.float32),
                       'dose': np.asarray(info['dose'], np.float32), 'process': np.asarray(info['process'], float)}
                with S.lock:
                    S.iters.append(rec)
                S.add_log(f"iter {info['iteration']:3d} | EI {rec['ei'][rec['chosen']]:.2e} | predicted "
                          f"{rec['mu'][rec['chosen']]:.4f} ± {rec['sigma'][rec['chosen']]:.4f} | observed "
                          f"{h.f_obs[-1]:.4f} | best {min(h.f_obs):.4f} | {'refined' if rec['refined'] else 'pool'}")
            return S.stop_requested

        bo.run(verbose=False, callback=callback)
        with S.lock:
            S.status = 'stopped' if S.stop_requested else 'done'
            S.t_end = time.time()
        S.add_log(f"BO {S.status} after {S.t_end - S.t0:.0f} s")
        save_run()
    except Exception as exc:                      # surface any failure in the page
        traceback.print_exc()
        with S.lock:
            S.status, S.error, S.t_end = 'error', f'{type(exc).__name__}: {exc}', time.time()
        S.add_log(f'ERROR {S.error}')


def start_run(params):
    with S.lock:
        if S.thread is not None and S.thread.is_alive():
            raise RuntimeError('A BO run is already in progress')

        def num(key, default, cast=int, lo=None, hi=None):
            v = cast(params.get(key, default))
            if (lo is not None and v < lo) or (hi is not None and v > hi):
                raise ValueError(f'{key} must be in [{lo}, {hi}]')
            return v
        settings = dict(
            n_init=num('n_init', BO_N_INIT, int, 2, 256), n_iter=num('n_iter', BO_N_ITER, int, 1, 500),
            n_candidates=num('n_candidates', BO_N_CANDIDATES, int, 8, 4096),
            n_refine=num('n_refine', BO_N_REFINE, int, 0, 64),
            refine_steps=num('refine_steps', BO_REFINE_STEPS, int, 0, 1000),
            n_samples=num('n_samples', N_PROCESS_SAMPLES, int, 1, 101),
            tolerance_scale=num('tolerance_scale', 1.0, float, 0, 5),
            xi=num('xi', BO_XI, float, 0, 1), seed=num('seed', 0, int, 0, 2**31 - 1),
            observer=params.get('observer', 'physics'),
            fixed={'dx': 0, 'dy': 0} if params.get('fix_drift') else {},
        )
        if settings['observer'] not in ('physics', 'unet'):
            raise ValueError('observer must be physics or unet')
        if settings['n_samples'] % 2 == 0:
            settings['n_samples'] += 1               # setpoint + antithetic pairs
        target, name = S.target, S.target_name
        S.reset()
        S.target, S.target_name = target, name
        S.settings, S.status, S.t0 = settings, 'running', time.time()
        S.thread = threading.Thread(target=run_bo_thread, args=(settings,), daemon=True)
        S.thread.start()
    return settings


# ----------------------------------------------------------------------------------------------------
# Figures (PNG bytes)
# ----------------------------------------------------------------------------------------------------
def fig_png(fig, dpi=100):
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=dpi)
    return buf.getvalue()


def error_rgb(hard, target):
    err = np.zeros(target.shape + (3,))
    err[hard & (target > 0)] = 1
    err[hard & (target == 0)] = (1, 0.25, 0.25)
    err[~hard & (target > 0)] = (0.3, 0.55, 1)
    return err


def nm_axes(ax, title):
    ax.set_title(title, fontsize=9)
    ax.set_xlabel('x (nm)', fontsize=8)
    ax.set_ylabel('y (nm)', fontsize=8)
    ax.tick_params(labelsize=7)


def render_target(target, name):
    fig = Figure(figsize=(3.2, 3.2), layout='constrained')
    ax = fig.add_subplot()
    ax.imshow(target, extent=EXTENT, origin='lower', cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    nm_axes(ax, f'{int(target.sum())} px = {target.sum() * PITCH**2:.0f} nm²')
    return fig_png(fig)


def render_twin(k, label):
    tw, target = S.twin(k), S.target
    h = S.history()
    p = dict(zip(PROCESS_NAMES, h['process'][k]))
    sc = tw['scores']
    fig = Figure(figsize=(17, 3.9), layout='constrained')
    axes = fig.subplots(1, 5)
    axes[0].imshow(target, extent=EXTENT, origin='lower', cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    nm_axes(axes[0], 'Target')
    on = tw['dose'][target > 0]
    im = axes[1].imshow(tw['dose'], extent=EXTENT, origin='lower', cmap='magma', vmin=0, vmax=DOSE_CAP,
                        interpolation='nearest')
    fig.colorbar(im, ax=axes[1], shrink=0.8).set_label('dose', fontsize=8)
    nm_axes(axes[1], f'Dose map | on target {on.mean():.2f} ± {on.std():.2f}')
    im = axes[2].imshow(tw['exposure'], extent=EXTENT, origin='lower', cmap='viridis', interpolation='nearest')
    xs = (np.arange(SIZE) + 0.5) * PITCH
    axes[2].contour(xs, xs, tw['exposure'], levels=[1.0], colors='w', linewidths=0.8)
    fig.colorbar(im, ax=axes[2], shrink=0.8).set_label('exposure', fontsize=8)
    nm_axes(axes[2], 'Twin exposure (white: E = 1)')
    axes[3].imshow(error_rgb(tw['hard'], target), extent=EXTENT, origin='lower', interpolation='nearest')
    nm_axes(axes[3], f"Twin pattern | IoU {sc['IoU']:.3f}, Dice {sc['Dice']:.3f}\n"
                     f"red extra {sc['extra_px']} px, blue missing {sc['missing_px']} px")
    axes[4].imshow(tw['unet'], extent=EXTENT, origin='lower', cmap='gray', vmin=0, vmax=1, interpolation='nearest')
    nm_axes(axes[4], f"U-Net soft map | vs twin soft IoU {sc['unet_vs_twin_softIoU']:.3f}")
    fig.suptitle(f"{label}: evaluation {k + 1} ({h['phase'][k]}{', gradient-refined' if h['refined'][k] else ''}) | "
                 f"robust soft IoU {1 - h['f_obs'][k]:.3f} ± {h['f_obs_std'][k]:.3f} | "
                 + ', '.join(f'{n}={v:.3g}' for n, v in p.items()), fontsize=10)
    return fig_png(fig)


def acq_data(i, axes):
    key = (i, tuple(axes))
    with S.lock:
        if key in S.acq_cache:
            return S.acq_cache[key]
        rec, surrogate, target, xi = S.iters[i], S.surrogate, S.target, S.settings['xi']
    grad = ei_dose_gradient(surrogate, target > 0, rec['dose'], rec['process'], rec['f_best'], xi)
    sl = ei_process_slice(surrogate, rec['dose'], rec['process'], rec['f_best'], xi, axes)
    out = {'grad': grad, 'slice': sl}
    with S.lock:
        S.acq_cache[key] = out
    return out


def render_acq(i, axes):
    with S.lock:
        rec, target = S.iters[i], S.target
    data = acq_data(i, axes)
    h = S.history()
    fig = Figure(figsize=(17, 3.9), layout='constrained')
    ax = fig.subplots(1, 4)
    on = rec['dose'][target > 0]
    im = ax[0].imshow(rec['dose'], extent=EXTENT, origin='lower', cmap='magma', vmin=0, vmax=DOSE_CAP,
                      interpolation='nearest')
    fig.colorbar(im, ax=ax[0], shrink=0.8).set_label('dose', fontsize=8)
    nm_axes(ax[0], f'Chosen dose map | {on.mean():.2f} ± {on.std():.2f}')
    g = data['grad']
    vmax = float(np.abs(g).max()) or 1.0
    shown = np.where(target > 0, g, np.nan)
    im = ax[1].imshow(shown, extent=EXTENT, origin='lower', cmap='RdBu_r', vmin=-vmax, vmax=vmax,
                      interpolation='nearest')
    ax[1].set_facecolor('0.85')
    fig.colorbar(im, ax=ax[1], shrink=0.8).set_label('∂ log EI / ∂ dose', fontsize=8)
    nm_axes(ax[1], 'Acquisition gradient per pixel\n(red: more dose raises EI, blue: less)')

    sl = data['slice']
    a, b = axes
    sa, sb = SPEC_BY_NAME[a], SPEC_BY_NAME[b]

    def edges(gv):
        if len(gv) == 1:
            return gv[0] - 0.5, gv[0] + 0.5
        d = (gv[1] - gv[0]) / 2
        return gv[0] - d, gv[-1] + d
    ext = (*edges(sl['gx']), *edges(sl['gy']))
    im = ax[2].imshow(sl['log_ei'], extent=ext, origin='lower', aspect='auto', cmap='inferno',
                      vmin=max(float(sl['log_ei'].max()) - 6, -12), interpolation='nearest')
    fig.colorbar(im, ax=ax[2], shrink=0.8).set_label('log10 EI', fontsize=8)
    ia, ib = PROCESS_NAMES.index(a), PROCESS_NAMES.index(b)
    upto = rec['eval_index']                       # designs observed before this pick
    obs = np.array(h['process'][:upto])
    ax[2].scatter(obs[:, ia], obs[:, ib], s=10, c='c', edgecolors='k', linewidths=0.3, label='observed')
    ax[2].plot(rec['process'][ia], rec['process'][ib], '*', ms=13, mfc='lime', mec='k', label='chosen')
    ax[2].set_xlabel(f'{a} ({sa.unit})' if sa.unit else a, fontsize=8)
    ax[2].set_ylabel(f'{b} ({sb.unit})' if sb.unit else b, fontsize=8)
    ax[2].set_title(f'EI over {a} × {b} (dose map and other\nparameters as chosen)', fontsize=9)
    ax[2].tick_params(labelsize=7)
    ax[2].legend(fontsize=7, loc='upper right')

    ei = np.maximum(rec['ei'], 1e-12)
    n_pool = rec['n_pool']
    sc = ax[3].scatter(rec['mu'][:n_pool], rec['sigma'][:n_pool], c=np.log10(ei[:n_pool]), s=10, cmap='viridis',
                       vmin=np.log10(ei).max() - 6, vmax=np.log10(ei).max(), label='random / local pool')
    ax[3].scatter(rec['mu'][n_pool:], rec['sigma'][n_pool:], c=np.log10(ei[n_pool:]), s=36, marker='D',
                  cmap='viridis', vmin=np.log10(ei).max() - 6, vmax=np.log10(ei).max(), edgecolors='k',
                  linewidths=0.4, label='gradient-refined')
    j = rec['chosen']
    ax[3].plot(rec['mu'][j], rec['sigma'][j], '*', ms=14, mfc='lime', mec='k', label='chosen')
    ax[3].axvline(rec['f_best'], c='r', lw=0.8, ls='--', label='f_best')
    fig.colorbar(sc, ax=ax[3], shrink=0.8).set_label('log10 EI', fontsize=8)
    ax[3].set_xlabel('U-Net mean μ of 1 − soft IoU', fontsize=8)
    ax[3].set_ylabel('σ over process variation', fontsize=8)
    ax[3].set_title('Candidate pool', fontsize=9)
    ax[3].tick_params(labelsize=7)
    ax[3].legend(fontsize=7, loc='upper right')
    fig.suptitle(f"Iteration {rec['iteration']} → evaluation {rec['eval_index'] + 1} | EI {rec['ei'][j]:.2e} | "
                 f"predicted {rec['mu'][j]:.4f} ± {rec['sigma'][j]:.4f}, observed {h['f_obs'][rec['eval_index']]:.4f} | "
                 f"f_best before {rec['f_best']:.4f} | {'gradient-refined' if rec['refined'] else 'pool'} pick",
                 fontsize=10)
    return fig_png(fig)


def render_convergence():
    h = S.history()
    f = np.array(h['f_obs'])
    it = np.arange(1, len(f) + 1)
    fig = Figure(figsize=(7, 4), layout='constrained')
    ax = fig.add_subplot()
    ax.plot(it, f, 'o', ms=3, label=f"observed ({S.settings['observer']})")
    ax.plot(it, np.minimum.accumulate(f), lw=2, label='best so far')
    ax.errorbar(it, h['f_mean'], yerr=h['f_std'], fmt='none', ecolor='gray', alpha=0.5, label='U-Net mean ± std')
    ax.axvline(h['n_init'] + 0.5, ls='--', c='k', lw=1)
    ax.set(title=S.target_name, xlabel='Evaluation', ylabel='1 − soft IoU (mean over process variation)')
    ax.legend(fontsize=8)
    return fig_png(fig, dpi=110)


def save_run():
    h = S.history()
    if h is None or h['n'] == 0:
        return
    slug = re.sub(r'[^a-z0-9]+', '_', S.target_name.lower()).strip('_')[:50]
    out = APP_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{slug}"
    out.mkdir(parents=True, exist_ok=True)
    best = int(np.argmin(h['f_obs']))
    with S.render_lock:
        (out / 'digital_twin_check.png').write_bytes(render_twin(best, 'Best design'))
        (out / 'convergence.png').write_bytes(render_convergence())
        if S.iters:
            (out / 'acquisition_last_iteration.png').write_bytes(render_acq(len(S.iters) - 1, ('halo', 'fraction')))
    tw = S.twin(best)
    summary = {'target': S.target_name, 'settings': S.settings, 'status': S.status,
               'n_evaluations': h['n'], 'best_evaluation': best + 1,
               'best_process': S.pspace.to_dict(h['process'][best]),
               'robust_softIoU_mean': 1 - h['f_obs'][best], 'robust_softIoU_std': h['f_obs_std'][best],
               'picked_by_gradient': bool(h['refined'][best]),
               'digital_twin_best': tw['scores'], 'runtime_s': S.t_end - S.t0}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=float))
    np.savez_compressed(out / 'best_dose_map.npz', dose_map=tw['dose'], target=S.target,
                        process=np.asarray(h['process'][best], float), process_names=np.array(PROCESS_NAMES))
    meta = {k: summary[k] for k in ('target', 'best_evaluation', 'robust_softIoU_mean', 'robust_softIoU_std',
                                    'picked_by_gradient', 'digital_twin_best')}
    export_twinlitho(out / 'twinlitho_json', S.target, tw['dose'], h['process'][best], meta=meta)
    shown = out.relative_to(PROJECT_DIR) if out.is_relative_to(PROJECT_DIR) else out   # no local paths in the page
    with S.lock:
        S.out_dir = str(shown)
    S.add_log(f'Saved to {shown}')


# ----------------------------------------------------------------------------------------------------
# State for the page
# ----------------------------------------------------------------------------------------------------
TARGET_FORM = {'source': 'bowtie', 'gap_nm': 1, 'lines': False}   # form values of the loaded target


def finite(v):
    v = float(v)
    return v if math.isfinite(v) else None


def state_json():
    with S.lock:
        st = {'status': S.status, 'error': S.error, 'target_name': S.target_name, 'settings': S.settings,
              'target_form': dict(TARGET_FORM), 'log': S.log[-60:], 'out_dir': S.out_dir,
              'elapsed': (S.t_end or time.time()) - S.t0 if S.t0 else 0,
              'n_iter_done': len(S.iters),
              'iterations': [{'iteration': r['iteration'], 'eval_index': r['eval_index'], 'refined': r['refined'],
                              'ei': finite(r['ei'][r['chosen']])} for r in S.iters]}
    h = S.history()
    if h is not None and h['n']:
        best = int(np.argmin(h['f_obs']))
        st['evals'] = {k: [finite(v) for v in h[k]] for k in ('f_obs', 'f_obs_std', 'f_mean', 'f_std', 'ei')}
        st['evals']['phase'], st['evals']['refined'] = h['phase'], h['refined']
        st['n_init'] = h['n_init'] or None
        tw = S.twin(best)
        st['best'] = {'index': best, 'robust_softIoU': 1 - h['f_obs'][best], 'robust_std': h['f_obs_std'][best],
                      'process': S.pspace.to_dict(h['process'][best]), 'twin': tw['scores']}
    if S.settings:
        st['planned'] = S.settings['n_init'] + S.settings['n_iter']
    return st


# ----------------------------------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):   # keep the console quiet
        pass

    def send(self, body, ctype='application/json', code=200):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, default=float).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def fail(self, exc, code=400):
        self.send({'error': f'{type(exc).__name__}: {exc}'}, code=code)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == '/':
                self.send(PAGE, 'text/html; charset=utf-8')
            elif url.path == '/api/state':
                self.send(state_json())
            elif url.path == '/api/meta':
                self.send({'families': LIBRARY_FAMILIES, 'process': [
                    {'name': s.name, 'low': s.low, 'high': s.high, 'unit': s.unit} for s in PROCESS_SPECS],
                    'defaults': {'n_init': BO_N_INIT, 'n_iter': BO_N_ITER, 'n_candidates': BO_N_CANDIDATES,
                                 'n_refine': BO_N_REFINE, 'refine_steps': BO_REFINE_STEPS,
                                 'n_samples': N_PROCESS_SAMPLES, 'xi': BO_XI},
                    'grid': {'size': SIZE, 'pitch': PITCH}, 'checkpoint': MODELS['info']})
            elif url.path == '/api/target.png':
                with S.render_lock:
                    self.send(render_target(S.target, S.target_name), 'image/png')
            elif url.path == '/api/twin.png':
                h = S.history()
                if h is None or h['n'] == 0:
                    raise KeyError('no evaluations yet')
                k = int(q['eval']) if q.get('eval') not in (None, '', 'best') else int(np.argmin(h['f_obs']))
                label = 'Best design' if k == int(np.argmin(h['f_obs'])) else 'Selected design'
                with S.render_lock:
                    self.send(render_twin(k, label), 'image/png')
            elif url.path == '/api/acq.png':
                with S.lock:
                    n = len(S.iters)
                if n == 0:
                    raise KeyError('no EI iterations yet')
                i = int(q.get('iter', n - 1))
                axes = (q.get('ax', 'halo'), q.get('ay', 'fraction'))
                if not 0 <= i < n or any(a not in PROCESS_NAMES for a in axes) or axes[0] == axes[1]:
                    raise ValueError('bad iteration or axes')
                with S.render_lock:
                    self.send(render_acq(i, axes), 'image/png')
            else:
                self.send({'error': 'not found'}, code=404)
        except KeyError as exc:
            self.fail(exc, 404)
        except Exception as exc:
            traceback.print_exc()
            self.fail(exc)

    def do_POST(self):
        n = int(self.headers.get('Content-Length', 0))
        if n > MAX_UPLOAD * 1.4:
            return self.fail(ValueError('request too large'), 413)
        try:
            body = json.loads(self.rfile.read(n) or b'{}')
            path = urlparse(self.path).path
            if path == '/api/target':
                src = body.get('source')
                TARGET_FORM.clear()
                TARGET_FORM.update({k: v for k, v in body.items() if k not in ('data', 'filename')})
                if src == 'library':
                    fam, seed = body['family'], int(body['seed'])
                    S.set_target(library_target(fam, seed), f'{fam} (seed {seed})')
                elif src == 'bowtie':
                    gap = float(body['gap_nm'])
                    if body.get('lines'):
                        line, space = float(body['line_nm']), float(body['space_nm'])
                        S.set_target(bowtie_lines(gap, line, space),
                                     f'bowtie, {gap:g} nm gap, wings of {line:g} nm lines / {space:g} nm spaces')
                    else:
                        S.set_target(bowtie_lines(gap), f'bowtie, {gap:g} nm gap')
                elif src == 'upload':
                    data = base64.b64decode(body['data'].split(',')[-1])
                    if len(data) > MAX_UPLOAD:
                        raise ValueError('file larger than 20 MB')
                    name = str(body.get('filename', 'upload'))
                    t = target_from_upload(name, data, invert=bool(body.get('invert')),
                                           threshold=float(body.get('threshold', 0.5)))
                    S.set_target(t, f'upload: {name[:60]}')
                else:
                    raise ValueError('unknown target source')
                self.send({'ok': True, 'target_name': S.target_name})
            elif path == '/api/run':
                self.send({'ok': True, 'settings': start_run(body)})
            elif path == '/api/stop':
                with S.lock:
                    if S.status == 'running':
                        S.stop_requested, S.status = True, 'stopping'
                S.add_log('Stop requested: finishing the current iteration')
                self.send({'ok': True})
            else:
                self.send({'error': 'not found'}, code=404)
        except Exception as exc:
            self.fail(exc)


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>TwinLitho BO dashboard</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{--bg:#f6f7f9;--card:#fff;--ink:#1d2330;--mute:#667085;--line:#e3e6eb;--acc:#2f6fdf;--ok:#1a7f4b;--bad:#c4361f}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink)}
header{padding:12px 20px;background:#141a26;color:#fff;display:flex;gap:16px;align-items:baseline}
header h1{font-size:17px;margin:0;font-weight:600}header span{color:#a9b4c6;font-size:12px}
.wrap{display:grid;grid-template-columns:330px 1fr;gap:16px;padding:16px;align-items:start}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;margin-bottom:16px}
.card h2{font-size:13px;text-transform:uppercase;letter-spacing:.04em;color:var(--mute);margin:0 0 10px}
label{display:block;font-size:12px;color:var(--mute);margin:6px 0 2px}
input,select{width:100%;padding:5px 7px;border:1px solid var(--line);border-radius:5px;font:inherit;background:#fff}
input[type=checkbox],input[type=radio]{width:auto;margin-right:6px}
.row{display:grid;grid-template-columns:1fr 1fr;gap:8px}.row3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px}
.tabs{display:flex;gap:4px;margin-bottom:8px}.tabs button{flex:1;background:#eef1f5;color:var(--ink);border:1px solid var(--line)}
.tabs button.on{background:var(--acc);color:#fff;border-color:var(--acc)}
button{padding:7px 12px;border:0;border-radius:5px;background:var(--acc);color:#fff;font:inherit;cursor:pointer}
button:disabled{opacity:.45;cursor:default}button.stop{background:var(--bad)}button.ghost{background:#eef1f5;color:var(--ink);border:1px solid var(--line)}
.hint{font-size:12px;color:var(--mute);margin-top:6px}.err{color:var(--bad);font-size:12px;margin-top:6px;white-space:pre-wrap}
#tprev{width:100%;border:1px solid var(--line);border-radius:6px;margin-top:8px}
.stats{display:flex;flex-wrap:wrap;gap:20px;align-items:center}.stat b{display:block;font-size:20px;font-weight:600}.stat small{color:var(--mute);font-size:11px;text-transform:uppercase}
.bar{height:6px;background:#e9edf2;border-radius:3px;overflow:hidden;margin-top:10px}.bar div{height:100%;background:var(--acc);width:0;transition:width .4s}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:12px;background:#eef1f5}
.badge.running,.badge.stopping{background:#e3edff;color:var(--acc)}.badge.done{background:#e2f5ea;color:var(--ok)}.badge.error{background:#fde6e2;color:var(--bad)}
.plotimg{width:100%;display:block;border-radius:4px;min-height:60px}.empty{color:var(--mute);font-size:13px;padding:20px 0}
.ctrl{display:flex;gap:10px;align-items:end;flex-wrap:wrap;margin-bottom:8px}.ctrl>div{min-width:110px}
#conv{width:100%;height:300px;display:block}#conv .pt{cursor:pointer}#tip{position:fixed;pointer-events:none;background:#141a26;color:#fff;font-size:12px;padding:5px 8px;border-radius:4px;display:none;z-index:5}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--mute);margin-top:4px}.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:4px;vertical-align:-1px}
table{border-collapse:collapse;font-size:12px;width:100%}td,th{padding:3px 6px;border-bottom:1px solid var(--line);text-align:left}
pre{background:#0f1420;color:#cfd8e6;font-size:11.5px;padding:10px;border-radius:6px;max-height:220px;overflow:auto;margin:0}
.loading{opacity:.55}
</style></head><body>
<header><h1>TwinLitho · Bayesian optimisation of a dose map</h1><span id="ckpt"></span></header>
<div class="wrap">
<aside>
 <div class="card"><h2>1 · Target</h2>
  <div class="tabs"><button data-t="bowtie" class="on">Bowtie</button><button data-t="library">Library</button><button data-t="upload">Upload</button></div>
  <div id="t-bowtie">
   <label>Tip gap (nm, even number of 0.5 nm px)</label><input id="gap" type="number" step="1" min="1" value="1">
   <label style="margin-top:8px"><input id="lines" type="checkbox">Fill wings with lines</label>
   <div class="row"><div><label>Line width (nm)</label><input id="line" type="number" step="0.5" min="0.5" value="1"></div>
   <div><label>Space (nm)</label><input id="space" type="number" step="0.5" min="0.5" value="1"></div></div>
  </div>
  <div id="t-library" hidden><div class="row"><div><label>Family</label><select id="family"></select></div>
   <div><label>Geometry seed</label><input id="gseed" type="number" value="2026"></div></div>
   <div class="hint">bowtie is the family the U-Net never saw in training.</div></div>
  <div id="t-upload" hidden>
   <label>Image (png, jpg, tif, bmp) or .npy mask</label><input id="file" type="file" accept=".png,.jpg,.jpeg,.tif,.tiff,.bmp,.npy">
   <div class="row"><div><label>Threshold <span id="thv">0.50</span></label><input id="thr" type="range" min="0.05" max="0.95" step="0.05" value="0.5"></div>
   <div><label>&nbsp;</label><label><input id="inv" type="checkbox">Invert (dark = pattern)</label></div></div>
   <div class="hint">Resized to 80 × 80 px (0.5 nm/px, 40 × 40 nm field); bright pixels are exposed.</div></div>
  <div style="margin-top:10px"><button id="loadT">Load target</button></div>
  <div id="terr" class="err"></div>
  <img id="tprev" alt="target preview">
  <div class="hint" id="tname"></div>
 </div>
 <div class="card"><h2>2 · BO settings</h2>
  <div class="row"><div><label>Initial designs</label><input id="n_init" type="number"></div><div><label>EI iterations</label><input id="n_iter" type="number"></div></div>
  <div class="row"><div><label>Candidates / iter</label><input id="n_candidates" type="number"></div><div><label>Refined by gradient</label><input id="n_refine" type="number"></div></div>
  <div class="row"><div><label>Refine steps</label><input id="refine_steps" type="number"></div><div><label>Process samples K</label><input id="n_samples" type="number"></div></div>
  <div class="row"><div><label>Tolerance scale</label><input id="tolerance_scale" type="number" step="0.1" value="1"></div><div><label>EI ξ</label><input id="xi" type="number" step="0.005"></div></div>
  <div class="row"><div><label>Observer</label><select id="observer"><option value="physics">physics twin</option><option value="unet">U-Net only</option></select></div><div><label>Seed</label><input id="seed" type="number" value="0"></div></div>
  <label style="margin-top:8px"><input id="fix_drift" type="checkbox">Hold drift at dx = dy = 0</label>
  <div style="display:flex;gap:8px;margin-top:12px"><button id="run">Run BO</button><button id="stop" class="stop" disabled>Stop</button></div>
  <div id="rerr" class="err"></div>
 </div>
</aside>
<main>
 <div class="card"><div class="stats">
   <div class="stat"><small>Status</small><span id="status" class="badge">idle</span></div>
   <div class="stat"><small>Evaluations</small><b id="nev">–</b></div>
   <div class="stat"><small>Best robust soft IoU</small><b id="bsi">–</b></div>
   <div class="stat"><small>Digital-twin IoU (best)</small><b id="bti">–</b></div>
   <div class="stat"><small>Elapsed</small><b id="el">–</b></div>
   <div class="stat" style="flex:1;min-width:200px"><small>Target</small><div id="tn2"></div></div>
  </div><div class="bar"><div id="prog"></div></div><div class="hint" id="outdir"></div></div>

 <div class="card"><h2>Convergence <span class="hint">(click a point to inspect that design)</span></h2>
  <svg id="conv" viewBox="0 0 900 300" preserveAspectRatio="none"></svg>
  <div class="legend"><span><i style="background:#111"></i>notebook setting</span><span><i style="background:#98a2b3"></i>initial design</span>
  <span><i style="background:#2f6fdf"></i>EI pick (pool)</span><span><i style="background:#e8730c"></i>EI pick (gradient-refined)</span>
  <span><i style="background:#1a7f4b;border-radius:0;height:3px"></i>best so far</span><span><i style="background:#c7ccd4;border-radius:0;width:3px"></i>U-Net mean ± std</span></div>
 </div>

 <div class="card"><h2>Acquisition function</h2>
  <div class="ctrl"><div style="flex:1;min-width:220px"><div style="font-size:12px;color:var(--mute);margin:6px 0 2px">Iteration <span id="itl">–</span> <label style="display:inline;margin-left:10px"><input id="follow" type="checkbox" checked>follow latest</label></div><input id="its" type="range" min="0" max="0" value="0" disabled></div>
   <div><label>EI slice x</label><select id="ax"></select></div><div><label>EI slice y</label><select id="ay"></select></div></div>
  <div id="acqbox"><div class="empty">Appears after the first EI iteration.</div></div>
 </div>

 <div class="card"><h2>Digital-twin check <span class="hint" id="twl"></span></h2>
  <div class="ctrl"><button class="ghost" id="showbest">Show best design</button></div>
  <div id="twinbox"><div class="empty">Run BO to see the digital-twin check.</div></div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:10px"><table id="sc"></table><table id="pp"></table></div>
 </div>

 <div class="card"><h2>Log</h2><pre id="log"></pre></div>
</main></div>
<div id="tip"></div>
<script>
const $=id=>document.getElementById(id);
let meta=null, st=null, tsrc='bowtie', sel='best', lastBest=-1, lastIter=-1, lastSel=null, lastAcqKey='', upload=null;
const fmt=(v,d=3)=>v==null?'–':Number(v).toFixed(d);

async function api(path, body){
  const r = await fetch(path, body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  const j = await r.json(); if(!r.ok) throw new Error(j.error||r.statusText); return j;
}
function img(box, src){ // swap image without flicker
  let im = box.querySelector('img');
  if(!im){ box.innerHTML=''; im=document.createElement('img'); im.className='plotimg'; box.appendChild(im);
    im.onerror=()=>{box.innerHTML='<div class="empty">Could not render this view.</div>'}; }
  box.classList.add('loading'); const n=new Image(); n.onload=()=>{im.src=n.src; box.classList.remove('loading')};
  n.onerror=()=>{box.classList.remove('loading')}; n.src=src;
}
document.querySelectorAll('.tabs button').forEach(b=>b.onclick=()=>{
  tsrc=b.dataset.t; document.querySelectorAll('.tabs button').forEach(x=>x.classList.toggle('on',x===b));
  ['bowtie','library','upload'].forEach(t=>$('t-'+t).hidden=t!==tsrc);});
$('thr').oninput=()=>$('thv').textContent=Number($('thr').value).toFixed(2);
$('file').onchange=()=>{const f=$('file').files[0]; if(!f) return; const rd=new FileReader();
  rd.onload=()=>{upload={filename:f.name,data:rd.result}}; rd.readAsDataURL(f);};
$('lines').onchange=()=>{$('line').disabled=$('space').disabled=!$('lines').checked};

$('loadT').onclick=async()=>{
  $('terr').textContent='';
  let body;
  if(tsrc==='bowtie') body={source:'bowtie',gap_nm:+$('gap').value,lines:$('lines').checked,line_nm:+$('line').value,space_nm:+$('space').value};
  else if(tsrc==='library') body={source:'library',family:$('family').value,seed:+$('gseed').value};
  else { if(!upload){$('terr').textContent='Choose a file first.';return;}
    body={source:'upload',...upload,invert:$('inv').checked,threshold:+$('thr').value}; }
  try{ await api('/api/target',body); refreshTarget(); sel='best'; lastBest=-1; lastIter=-1; lastAcqKey='';
    $('acqbox').innerHTML='<div class="empty">Appears after the first EI iteration.</div>';
    $('twinbox').innerHTML='<div class="empty">Run BO to see the digital-twin check.</div>'; $('sc').innerHTML=$('pp').innerHTML=''; poll(); }
  catch(e){ $('terr').textContent=e.message; }
};
function refreshTarget(){ $('tprev').src='/api/target.png?v='+Date.now(); }

$('run').onclick=async()=>{
  $('rerr').textContent='';
  const body={observer:$('observer').value,fix_drift:$('fix_drift').checked};
  ['n_init','n_iter','n_candidates','n_refine','refine_steps','n_samples','tolerance_scale','xi','seed'].forEach(k=>body[k]=+$(k).value);
  try{ await api('/api/run',body); sel='best'; lastBest=-1; lastIter=-1; lastAcqKey='';
    $('acqbox').innerHTML='<div class="empty">Appears after the first EI iteration.</div>';
    $('twinbox').innerHTML='<div class="empty">Waiting for the first evaluations…</div>'; poll(); }
  catch(e){ $('rerr').textContent=e.message; }
};
$('stop').onclick=()=>api('/api/stop',{}).then(poll);
$('showbest').onclick=()=>{sel='best'; lastSel=null; updateTwin(true);};
$('its').oninput=()=>{$('follow').checked=false; updateAcq(true);};
$('follow').onchange=()=>updateAcq(true);
$('ax').onchange=$('ay').onchange=()=>updateAcq(true);

// --- convergence chart (SVG) ---
function drawConv(){
  const svg=$('conv'), W=900, H=300, m={l:52,r:12,t:12,b:34};
  if(!st||!st.evals){ svg.innerHTML='<text x="450" y="150" text-anchor="middle" fill="#98a2b3" font-size="13">No evaluations yet</text>'; return; }
  const e=st.evals, n=e.f_obs.length, N=Math.max(st.planned||n,n);
  const ys=[]; e.f_obs.forEach((v,i)=>{ys.push(v); if(e.f_mean[i]!=null){ys.push(e.f_mean[i]+(e.f_std[i]||0)); ys.push(e.f_mean[i]-(e.f_std[i]||0));}});
  let y0=Math.max(0,Math.min(...ys)-0.02), y1=Math.min(1.05,Math.max(...ys)+0.02); if(y1-y0<0.05) y1=y0+0.05;
  const X=i=>m.l+(i+0.5)/N*(W-m.l-m.r), Y=v=>m.t+(1-(v-y0)/(y1-y0))*(H-m.t-m.b);
  let s='';
  for(let k=0;k<=5;k++){const v=y0+(y1-y0)*k/5; s+=`<line x1="${m.l}" x2="${W-m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="#eef1f5"/><text x="${m.l-6}" y="${Y(v)+4}" text-anchor="end" font-size="11" fill="#667085">${v.toFixed(2)}</text>`;}
  const step=Math.max(1,Math.ceil(N/12)); for(let i=0;i<N;i+=step) s+=`<text x="${X(i)}" y="${H-m.b+15}" text-anchor="middle" font-size="11" fill="#667085">${i+1}</text>`;
  s+=`<text x="${(W+m.l)/2}" y="${H-4}" text-anchor="middle" font-size="11" fill="#667085">Evaluation</text>`;
  s+=`<text transform="translate(13,${(H-m.b+m.t)/2}) rotate(-90)" text-anchor="middle" font-size="11" fill="#667085">1 − soft IoU (robust)</text>`;
  if(st.n_init) s+=`<line x1="${X(st.n_init-0.5)}" x2="${X(st.n_init-0.5)}" y1="${m.t}" y2="${H-m.b}" stroke="#333" stroke-dasharray="4 3"/>`;
  e.f_mean.forEach((v,i)=>{ if(v==null) return; const sd=e.f_std[i]||0; s+=`<line x1="${X(i)}" x2="${X(i)}" y1="${Y(v-sd)}" y2="${Y(v+sd)}" stroke="#c7ccd4" stroke-width="3"/>`;});
  let best=Infinity, path=''; e.f_obs.forEach((v,i)=>{best=Math.min(best,v); path+=(i?'L':'M')+X(i)+' '+Y(best);});
  s+=`<path d="${path}" fill="none" stroke="#1a7f4b" stroke-width="2.2"/>`;
  const selIdx = sel==='best'? (st.best?st.best.index:-1) : sel;
  e.f_obs.forEach((v,i)=>{
    const ph=e.phase[i], col= ph==='nominal'?'#111': ph==='init'?'#98a2b3': (e.refined[i]?'#e8730c':'#2f6fdf');
    const tip=`Evaluation ${i+1} (${ph}${e.refined[i]?', gradient-refined':''})<br>observed ${fmt(v,4)} ± ${fmt(e.f_obs_std[i],4)} → soft IoU ${fmt(1-v,3)}<br>U-Net ${fmt(e.f_mean[i],4)} ± ${fmt(e.f_std[i],4)}${e.ei[i]!=null?'<br>EI '+Number(e.ei[i]).toExponential(2):''}`;
    if(i===selIdx) s+=`<circle cx="${X(i)}" cy="${Y(v)}" r="8" fill="none" stroke="#c4361f" stroke-width="2"/>`;
    s+=`<circle class="pt" data-i="${i}" data-tip="${tip}" cx="${X(i)}" cy="${Y(v)}" r="${ph==='ei'?4.2:3.5}" fill="${col}"/>`;
  });
  svg.innerHTML=s;
  svg.querySelectorAll('.pt').forEach(c=>{
    c.onmousemove=ev=>{const t=$('tip'); t.innerHTML=c.dataset.tip; t.style.display='block'; t.style.left=(ev.clientX+12)+'px'; t.style.top=(ev.clientY+12)+'px';};
    c.onmouseleave=()=>$('tip').style.display='none';
    c.onclick=()=>{sel=+c.dataset.i; drawConv(); updateTwin(true);};
  });
}

function updateTwin(force){
  if(!st||!st.evals) return;
  const k = sel==='best'? st.best.index : sel;
  const key = k+'|'+st.evals.f_obs.length*(sel==='best'?1:0);
  if(!force && key===lastSel) return; lastSel=key;
  img($('twinbox'), `/api/twin.png?eval=${k}&v=${Date.now()}`);
  $('twl').textContent = sel==='best' ? `(best so far: evaluation ${k+1})` : `(selected: evaluation ${k+1})`;
}
function updateAcq(force){
  const n=st?st.n_iter_done:0, s=$('its');
  if(!n){ s.disabled=true; $('itl').textContent='–'; return; }
  s.disabled=false; s.max=n-1; if($('follow').checked) s.value=n-1;
  const i=+s.value, it=st.iterations[i]; $('itl').textContent=`${it.iteration} / ${n}`;
  if($('ax').value===$('ay').value) return;
  const key=`${i}|${$('ax').value}|${$('ay').value}`;
  if(!force && key===lastAcqKey) return; lastAcqKey=key;
  img($('acqbox'), `/api/acq.png?iter=${i}&ax=${$('ax').value}&ay=${$('ay').value}&v=${Date.now()}`);
}
function tables(){
  if(!st||!st.best){return;}
  const b=st.best, t=b.twin;
  $('sc').innerHTML=`<tr><th colspan=2>Best design vs target (digital twin)</th></tr>
   <tr><td>Robust soft IoU (K samples)</td><td>${fmt(b.robust_softIoU)} ± ${fmt(b.robust_std)}</td></tr>
   <tr><td>Twin IoU / Dice (hard, E ≥ 1)</td><td>${fmt(t.IoU,4)} / ${fmt(t.Dice,4)}</td></tr>
   <tr><td>Twin soft IoU</td><td>${fmt(t.soft_IoU,4)}</td></tr><tr><td>Mean edge distance</td><td>${fmt(t.edge_nm,3)} nm</td></tr>
   <tr><td>Extra / missing pixels</td><td>${t.extra_px} / ${t.missing_px}</td></tr>
   <tr><td>U-Net vs twin soft IoU</td><td>${fmt(t.unet_vs_twin_softIoU,4)}</td></tr>`;
  $('pp').innerHTML='<tr><th>Process parameter</th><th>Best</th><th>Bounds</th></tr>'+meta.process.map(p=>
    `<tr><td>${p.name}${p.unit?' ('+p.unit+')':''}</td><td>${typeof b.process[p.name]==='number'?Number(b.process[p.name]).toPrecision(3):b.process[p.name]}</td><td>${p.low} – ${p.high}</td></tr>`).join('');
}

async function poll(){
  try{ st=await api('/api/state'); }catch(e){ return; }
  const running = st.status==='running'||st.status==='stopping';
  $('status').textContent=st.status; $('status').className='badge '+st.status;
  $('run').disabled=running; $('stop').disabled=st.status!=='running'; $('loadT').disabled=running;
  const n=st.evals?st.evals.f_obs.length:0; $('nev').textContent= st.planned? `${n} / ${st.planned}` : '–';
  $('prog').style.width = st.planned? (100*n/st.planned)+'%':'0';
  $('bsi').textContent = st.best? fmt(st.best.robust_softIoU): '–';
  $('bti').textContent = st.best? fmt(st.best.twin.IoU,4): '–';
  $('el').textContent = st.elapsed? Math.round(st.elapsed)+' s':'–';
  $('tn2').textContent=st.target_name; $('tname').textContent=st.target_name;
  $('outdir').textContent = st.out_dir? 'Saved to '+st.out_dir : (st.error? 'Error: '+st.error : '');
  $('log').textContent=st.log.join('\n'); $('log').scrollTop=1e9;
  drawConv(); tables();
  if(st.best && st.best.index!==lastBest){ lastBest=st.best.index; if(sel==='best') updateTwin(true); }
  else updateTwin(false);
  if(st.n_iter_done!==lastIter){ lastIter=st.n_iter_done; updateAcq(false); }
}

// Show the target and settings of the current run (after a reload or in a second tab), not the defaults.
function restoreForm(s){
  const tf=s.target_form||{};
  if(tf.source==='bowtie'||tf.source==='library'){
    document.querySelector(`.tabs button[data-t="${tf.source}"]`).click();
    if(tf.source==='bowtie'){ $('gap').value=tf.gap_nm; $('lines').checked=!!tf.lines;
      if(tf.line_nm) $('line').value=tf.line_nm; if(tf.space_nm) $('space').value=tf.space_nm; }
    else { $('family').value=tf.family; $('gseed').value=tf.seed; }
  }
  const set=s.settings; if(!set) return;
  ['n_init','n_iter','n_candidates','n_refine','refine_steps','n_samples','tolerance_scale','xi','seed']
    .forEach(k=>{ if(set[k]!==undefined && $(k)) $(k).value=set[k]; });
  $('observer').value=set.observer; $('fix_drift').checked=!!(set.fixed&&('dx' in set.fixed));
}

(async()=>{
  meta=await api('/api/meta');
  $('ckpt').textContent=meta.checkpoint;
  $('family').innerHTML=meta.families.map(f=>`<option>${f}</option>`).join(''); $('family').value='bowtie';
  for(const k in meta.defaults) if($(k)) $(k).value=meta.defaults[k];
  const opts=meta.process.map(p=>`<option>${p.name}</option>`).join(''); $('ax').innerHTML=$('ay').innerHTML=opts;
  $('ax').value='halo'; $('ay').value='fraction';
  try{ restoreForm(await api('/api/state')); }catch(e){}
  refreshTarget(); poll(); setInterval(poll,1500);
})();
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=8050)
    ap.add_argument('--checkpoint', default=str(DEFAULT_CHECKPOINT))
    ap.add_argument('--open', action='store_true', help='open the dashboard in the default web browser')
    args = ap.parse_args()

    device = default_device()
    model, ckpt = load_unet(args.checkpoint, device)
    MODELS['unet'] = UNetDevelopModel(model, ckpt)
    MODELS['physics'] = PhysicsDevelopModel(BatchSimulator(device=device))
    MODELS['info'] = (f"U-Net epoch {ckpt['epoch']}, val soft IoU {ckpt['val_metrics']['soft_iou']:.3f} · "
                      f"{device} · grid {SIZE}×{SIZE} px @ {PITCH} nm")
    print(MODELS['info'])
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f'http://{"localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host}:{args.port}'
    print(f'BO dashboard on {url}  (Ctrl+C to quit)')
    if args.open:                                # the server is listening, so the page loads at once
        import webbrowser
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
