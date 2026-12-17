"""The TwinLitho challenge benchmark (slides 8 and 9) for the U-Net surrogate and U-Net BO.

Three conditions, exactly as in Challenge_statement/TwinLitho_Challenge.ipynb (cells 16 to 18; dataset/challenge.py):
  * Held-out layouts : lines, dots, rings with seeds 100-103 (12 layouts), nominal process
  * Unseen bowties   : bowtie seeds 200-207 (8 layouts), nominal process
  * Process shift    : the same 12 layouts, planned with the nominal process and scored with a
                       shifted one (core 1.35 nm, gain 0.87, drift (4, 0) px)
Nominal process = SEM PMMA/Si with drift (2, -1) px. IoU = hard developed pattern (E >= 1) vs target.

Steps (each resumable; results in results/challenge_benchmark/), run from the code/ folder:
    python -m bo.challenge_benchmark bo         # U-Net BO plan for the 20 layouts (~5 min each on a GPU)
    python -m bo.challenge_benchmark accuracy   # panel A: U-Net vs twin IoU per condition and data split
    python -m bo.challenge_benchmark plot       # two-panel figure iou_benchmark.png
    python -m bo.challenge_benchmark all

Outputs: bo_plans/<family>_<seed>.npz (best dose map + timing), bo_times.csv (wall-clock time of every
BO run), benchmark_summary.csv/.md (slide 11 metrics per split and method), unet_accuracy.csv, benchmark_with_unet_bo.csv (challenge CSV format + U-Net BO rows),
iou_benchmark.png and iou_benchmark.json.

U-Net BO here plans the dose map only: all 7 process parameters are held at the challenge's nominal
values (the planner may not change the process), and the BO's process-variation uncertainty is the
same as elsewhere (K = 17 perturbations within the tolerances). The shifted process is never seen by
the planner. Reference rows for Uniform, Physics 35, ML and ML + refine 5 come from the challenge
notebook's Challenge_statement/Baseline_results/benchmark.csv (the 128 records behind slide 9).
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from bo.config import (BO_LOCAL_DOSE_SIGMA, BO_LOCAL_PROCESS_SIGMA, BO_N_CANDIDATES, BO_N_INIT, BO_N_ITER,
                       BO_N_REFINE, BO_REFINE_LR, BO_REFINE_STEPS, BO_XI, N_PROCESS_SAMPLES)
from dataset.config import RANDOM_SEED, SPLIT_SEED_OFFSET
from twinlitho.config import PITCH, RESULTS_DIR, SIZE
from unet.config import DEFAULT_CHECKPOINT
from bo.design_space import NOMINAL_PROCESS, PROCESS_NAMES, process_dict, random_dose_map, sample_generator
from twinlitho.sim import Process, TwinLitho, geometry, metrics
from dataset.challenge import (CHALLENGE_CSV, CONDITIONS, NOMINAL, SHIFTED, TEST_CASES, UNSEEN_CASES,
                               challenge_target)

OUT = RESULTS_DIR / 'challenge_benchmark'
METHODS = ['Uniform', 'Physics 35', 'ML', 'ML + refine 5', 'U-Net BO']
SPLITS = ('train', 'val', 'test')


def as_vector(p):
    return np.array([getattr(p, n) for n in PROCESS_NAMES], float)


assert np.allclose(as_vector(NOMINAL), NOMINAL_PROCESS)


class TimedObjective:
    """Wraps an objective and adds up the wall time of its evaluate() calls (results are NumPy, so synced)."""

    def __init__(self, objective):
        self.objective, self.seconds = objective, 0.0

    def evaluate(self, *args):
        t0 = time.perf_counter()
        out = self.objective.evaluate(*args)
        self.seconds += time.perf_counter() - t0
        return out

    def __getattr__(self, name):
        return getattr(self.objective, name)


# ------------------------------------------------------------------------------------------------
# Panel B: U-Net BO plans for the 20 benchmark layouts
# ------------------------------------------------------------------------------------------------
def run_bo_plans():
    import torch
    from bo.bayes_opt import ImageBO
    from bo.design_space import ProcessSpace, process_variation_offsets
    from twinlitho.batch import BatchSimulator, default_device
    from unet.surrogate import PhysicsDevelopModel, RobustIoUObjective, UNetDevelopModel
    from unet.model import load_unet

    device = default_device()
    model, ckpt = load_unet(DEFAULT_CHECKPOINT, device)
    unet, phys = UNetDevelopModel(model, ckpt), PhysicsDevelopModel(BatchSimulator(device=device))
    pspace = ProcessSpace(dict(zip(PROCESS_NAMES, NOMINAL_PROCESS)))        # dose map only
    offsets = process_variation_offsets(N_PROCESS_SAMPLES, np.random.default_rng(0), 1.0)
    plan_dir = OUT / 'bo_plans'
    plan_dir.mkdir(parents=True, exist_ok=True)
    for family, seed in TEST_CASES + UNSEEN_CASES:
        path = plan_dir / f'{family}_{seed}.npz'
        if path.exists():
            continue
        target = challenge_target(family, seed)
        observer = TimedObjective(RobustIoUObjective(phys, target, offsets))
        bo = ImageBO(target, pspace, RobustIoUObjective(unet, target, offsets),
                     observer, n_init=BO_N_INIT, n_iter=BO_N_ITER,
                     n_candidates=BO_N_CANDIDATES, n_refine=BO_N_REFINE, refine_steps=BO_REFINE_STEPS,
                     refine_lr=BO_REFINE_LR, local_dose_sigma=BO_LOCAL_DOSE_SIGMA,
                     local_process_sigma=BO_LOCAL_PROCESS_SIGMA, xi=BO_XI, seed=0)
        t0 = time.perf_counter()
        h = bo.run(verbose=False)
        seconds = time.perf_counter() - t0
        b = h.best_index()
        np.savez_compressed(path, target=target, dose=h.dose[b].astype(float), process=h.process[b],
                            seconds=seconds, twin_seconds=observer.seconds, robust_f=h.f_obs[b], refined=h.refined[b], best_evaluation=b + 1,
                            n_evaluations=len(h.f_obs), n_target_pixels=int(target.sum()),
                            device=str(torch.cuda.get_device_name() if torch.cuda.is_available() else device))
        iou = metrics(TwinLitho(NOMINAL).forward(h.dose[b]) >= 1, target, PITCH)['IoU']
        print(f'{family:6s} {seed} | {seconds:5.0f} s | robust soft IoU {1 - h.f_obs[b]:.3f} | '
              f'nominal IoU {iou:.3f}', flush=True)
        write_times()


def write_times():
    """bo_times.csv: wall-clock time of every U-Net BO run (all 56 evaluations incl. twin checks)."""
    rows = []
    for family, seed in TEST_CASES + UNSEEN_CASES:
        path = OUT / 'bo_plans' / f'{family}_{seed}.npz'
        if not path.exists():
            continue
        z = np.load(path)
        sec, n, twin = float(z['seconds']), int(z['n_evaluations']), float(z['twin_seconds'])
        rows.append(dict(family=family, seed=seed, target_pixels=int(z['n_target_pixels']), seconds=round(sec, 2),
                         twin_query_seconds=round(twin, 2), seconds_without_twin_queries=round(sec - twin, 2),
                         evaluations=n, seconds_per_evaluation=round(sec / n, 3), best_evaluation=int(z['best_evaluation']),
                         picked_by_gradient=bool(z['refined']), robust_softIoU=round(1 - float(z['robust_f']), 4),
                         device=str(z['device'])))
    if rows:
        with open(OUT / 'bo_times.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


def bo_rows():
    """Benchmark rows for U-Net BO in the challenge CSV format (missing plans are skipped)."""
    rows = []
    twins = {'Held-out layouts': TwinLitho(NOMINAL), 'Unseen bowties': TwinLitho(NOMINAL),
             'Process shift': TwinLitho(SHIFTED)}
    for cond, cases in (('Held-out layouts', TEST_CASES), ('Unseen bowties', UNSEEN_CASES),
                        ('Process shift', TEST_CASES)):
        for family, seed in cases:
            path = OUT / 'bo_plans' / f'{family}_{seed}.npz'
            if not path.exists():
                continue
            z = np.load(path)
            score = metrics(twins[cond].forward(z['dose']) >= 1, z['target'], PITCH)
            rows.append(dict(split=cond, family=family, seed=seed, method='U-Net BO', ms=1e3 * float(z['seconds']),
                             mean_dose=float(z['dose'].mean()), **score))
    return rows


# ------------------------------------------------------------------------------------------------
# Panel A: U-Net forward accuracy per condition and data split
# ------------------------------------------------------------------------------------------------
def unet_accuracy(n=300):
    """IoU between the U-Net's hard pattern (p >= 0.5) and the twin's (E >= 1), per condition and split.

    Layouts use the split's geometry seeds (same offsets as the training data); families follow the
    condition (lines/dots/rings or bowtie). Dose maps are drawn from the training distribution;
    the process is the condition's (nominal or shifted) for every sample. Mean over samples whose
    twin pattern is not empty.
    """
    import torch
    from twinlitho.batch import BatchSimulator, default_device
    from unet.metrics import iou_dice, soft_iou
    from unet.model import load_unet

    device = default_device()
    model, _ = load_unet(DEFAULT_CHECKPOINT, device)
    sim = BatchSimulator(device=device)
    rows = []
    for cond in CONDITIONS:
        fams = ('bowtie',) if cond == 'Unseen bowties' else ('lines', 'dots', 'rings')
        proc = as_vector(SHIFTED if cond == 'Process shift' else NOMINAL)
        for split in SPLITS:
            off = SPLIT_SEED_OFFSET[split]
            targets = np.stack([geometry(fams[i % len(fams)], off + i, SIZE, PITCH) for i in range(n)])
            rng = np.random.default_rng(RANDOM_SEED + off + 17)
            doses = np.stack([random_dose_map(t, rng, *g) for t, g in zip(targets, sample_generator(n, rng))])
            process = np.tile(proc, (n, 1))
            exposure = sim.exposure(doses, process_dict(process))
            twin_hard = sim.develop(exposure).bool().cpu()
            twin_soft = sim.develop_soft(exposure, process[:, PROCESS_NAMES.index('contrast')]).float().cpu()
            with torch.no_grad():
                pred = torch.cat([torch.sigmoid(model(torch.as_tensor(doses[s:s + 100], dtype=torch.float32, device=device),
                                                      torch.as_tensor(process[s:s + 100], dtype=torch.float32, device=device)
                                                      ).float())[:, 0].cpu() for s in range(0, n, 100)])
            iou, _ = iou_dice(pred >= 0.5, twin_hard)
            siou = soft_iou(pred, twin_soft)
            dev = twin_hard.flatten(1).any(1)
            rows.append(dict(condition=cond, split=split, n=int(dev.sum()), IoU=float(iou[dev].mean()),
                             IoU_std=float(iou[dev].std()), soft_IoU=float(siou[dev].mean())))
            print(f"{cond:17s} {split:5s} | n {int(dev.sum()):3d} | IoU {rows[-1]['IoU']:.3f} | "
                  f"soft IoU {rows[-1]['soft_IoU']:.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'unet_accuracy.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


# ------------------------------------------------------------------------------------------------
# Page-11 summary: fidelity, speed and robustness per test split
# ------------------------------------------------------------------------------------------------
def summary_table(bench):
    """benchmark_summary.csv/.md: per condition and method, as asked on slide 11 of the challenge:
    mean IoU (primary), Dice, mean symmetric contour distance (nm, over defined contours), number of
    undefined contour distances, mean applied dose (over the 80 x 80 field, as in the challenge CSV)
    and prediction time per layout. Time covers dose prediction only (no training, no forward scoring).
    For U-Net BO the time is the whole BO run, which includes 56 queries of the physics twin inside the
    loop; the time without those queries is given as well. Reference methods ran on the CPU (challenge
    notebook), U-Net BO on the GPU of the same machine."""
    times = {(r['family'], int(r['seed'])): r for r in write_times()}
    out = []
    for cond in CONDITIONS:
        for m in METHODS:
            rows = [r for r in bench if r['split'] == cond and r['method'] == m]
            if not rows:
                continue
            edge = np.array([float(r['edge_nm']) if r['edge_nm'] not in ('', None) else np.nan for r in rows], float)
            ms = np.array([float(r['ms']) for r in rows])
            row = dict(split=cond, method=m, layouts=len(rows),
                       IoU=np.mean([float(r['IoU']) for r in rows]), Dice=np.mean([float(r['Dice']) for r in rows]),
                       edge_nm=float(np.nanmean(edge)) if np.isfinite(edge).any() else np.nan,
                       undefined_edges=int((~np.isfinite(edge)).sum()),
                       mean_dose=np.mean([float(r['mean_dose']) for r in rows]),
                       time_ms_per_layout=float(ms.mean()), time_ms_without_twin_queries=np.nan)
            if m == 'U-Net BO':
                row['time_ms_without_twin_queries'] = 1e3 * float(np.mean(
                    [times[(r['family'], int(r['seed']))]['seconds_without_twin_queries'] for r in rows]))
            out.append(row)
    with open(OUT / 'benchmark_summary.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    lines = ['| Split | Method | n | IoU | Dice | Contour dist. (nm) | Undefined | Mean dose | Time / layout |',
             '|---|---|---|---|---|---|---|---|---|']
    for r in out:
        t = r['time_ms_per_layout']
        tt = f'{t / 1e3:.0f} s' if t > 1e4 else f'{t:.2f} ms'
        if np.isfinite(r['time_ms_without_twin_queries']):
            tt += f" ({r['time_ms_without_twin_queries'] / 1e3:.0f} s w/o twin queries)"
        edge = 'undefined' if not np.isfinite(r['edge_nm']) else f"{r['edge_nm']:.2f}"
        lines.append(f"| {r['split']} | {r['method']} | {r['layouts']} | {r['IoU']:.3f} | {r['Dice']:.3f} | {edge} | "
                     f"{r['undefined_edges']}/{r['layouts']} | {r['mean_dose']:.3f} | {tt} |")
    (OUT / 'benchmark_summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return out


# ------------------------------------------------------------------------------------------------
# Our BO cases, sorted into the three challenge conditions
# ------------------------------------------------------------------------------------------------
SHIFT_DELTA = {'core': 0.25, 'gain': 0.87, 'dx': 2, 'dy': 1}     # challenge shift relative to nominal


def shifted_process(p):
    """The challenge's process shift applied to any process vector: core +0.25 nm, gain x0.87,
    drift +(2, 1) px. For the challenge nominal (core 1.1, gain 1, drift (2, -1)) this gives exactly
    the challenge's shifted process (core 1.35, gain 0.87, drift (4, 0))."""
    q = dict(zip(PROCESS_NAMES, np.asarray(p, float)))
    q['core'] += SHIFT_DELTA['core']
    q['gain'] *= SHIFT_DELTA['gain']
    q['dx'] += SHIFT_DELTA['dx']
    q['dy'] += SHIFT_DELTA['dy']
    return np.array([q[n] for n in PROCESS_NAMES])


def twin_iou(target, dose, process):
    q = dict(zip(PROCESS_NAMES, np.asarray(process, float)))
    twin = TwinLitho(Process(pitch=PITCH, core=q['core'], halo=q['halo'], fraction=q['fraction'], gain=q['gain'],
                             contrast=q['contrast'], dx=int(round(q['dx'])), dy=int(round(q['dy']))))
    return metrics(twin.forward(np.clip(dose, 0, 4)) >= 1, target, PITCH)


def our_bo_cases():
    """IoU (developed pattern vs target, reference twin) of every BO run so far, per challenge condition.

    Held-out layouts: BO cases on the trained families (lines, dots, rings); unseen bowties: bowtie
    cases; process shift: the held-out cases re-scored with the challenge shift applied to their own
    BO process. Benchmark sets (bo_plans) enter as one mean bar per condition.
    """
    cases = []                                   # (label, source, family, target, dose, process)
    nb = RESULTS_DIR / 'bo_notebook'
    if (nb / 'summary.json').exists():
        maps = np.load(nb / 'best_dose_maps.npz')
        for fam in json.loads((nb / 'summary.json').read_text())['cases']:
            cases.append((fam, 'Notebook', fam, maps[f'{fam}_target'], maps[f'{fam}_dose_map'], maps[f'{fam}_process']))
    for sub, label in (('bowtie_gap_1nm', 'bowtie 1 nm gap'), ('bowtie_lines_1nm', 'bowtie 1 nm lines')):
        if (nb / sub / 'best_dose_map.npz').exists():
            z = np.load(nb / sub / 'best_dose_map.npz')
            cases.append((label, 'Notebook', 'bowtie', z['target'], z['dose_map'], z['process']))
    for d in sorted((RESULTS_DIR / 'bo').glob('*/best_design.npz')):
        fam = json.loads((d.parent / 'summary.json').read_text())['family']
        z = np.load(d)
        cases.append((f"{fam} (run_bo.py)", 'run_bo.py', fam, z['target'], z['dose'], z['process']))
    for d in sorted((RESULTS_DIR / 'bo_app').glob('*/best_dose_map.npz')):
        name = json.loads((d.parent / 'summary.json').read_text())['target']
        z = np.load(d)
        fam = next((f for f in ('lines', 'dots', 'rings', 'bowtie') if name.startswith(f)), 'bowtie')
        cases.append((name.replace('upload: ', '').replace(', ', ' ').replace('wings of ', '')[:20] + ' (app)', 'Dashboard',
                      fam, z['target'], z['dose_map'], z['process']))

    rows = []
    for label, source, fam, target, dose, process in cases:
        cond = 'Unseen bowties' if fam == 'bowtie' else 'Held-out layouts'
        cat = ('bowtie 1 nm lines' if '1 nm lines' in label else 'bowtie 1 nm gap' if '1 nm gap' in label else fam)
        rows.append(dict(condition=cond, category=cat, case=label, source=source, n=1,
                         **twin_iou(target, dose, process)))
        if cond == 'Held-out layouts':
            rows.append(dict(condition='Process shift', category=cat, case=label, source=source, n=1,
                             **twin_iou(target, dose, shifted_process(process))))
    for cond in CONDITIONS:                      # challenge benchmark sets, planned at nominal
        b = [r for r in bo_rows() if r['split'] == cond]
        if b:
            rows.append(dict(condition=cond, category='challenge set', case=f'challenge set, mean (n={len(b)})',
                             source='Benchmark set', n=len(b),
                             IoU=float(np.mean([r['IoU'] for r in b])), Dice=float(np.mean([r['Dice'] for r in b])),
                             edge_nm=float(np.nanmean([r['edge_nm'] for r in b]))))
    with open(OUT / 'our_bo_cases.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['condition', 'category', 'case', 'source', 'n', 'IoU', 'Dice', 'edge_nm'])
        w.writeheader()
        w.writerows(rows)
    return rows


# ------------------------------------------------------------------------------------------------
# Figure
# ------------------------------------------------------------------------------------------------
INK, INK2, GRID = '#1f1f1f', '#5c5c5c', '#e3e3e3'
# Palette: default validated categorical slots (dataviz reference palette), fixed order.
# Panel A uses slots 1-3, panel B slots 4-7, so no hue means two different things in one figure.
SPLIT_COLORS = {'train': '#257de0', 'val': '#f47230', 'test': '#00b894'}
SPLIT_NAMES = {'train': 'Train', 'val': 'Validation', 'test': 'Test'}
# Panel B: one colour per target category, slots 4-7 (panel A / Fig. 7 already use slots 1-3 for the data splits);
# the challenge set is an aggregate over another set of layouts, so it gets a neutral grey. The two special
# bowties share the bowtie hue and are told apart by hatching (and the legend), not by colour alone.
CATEGORY_STYLE = {
    'lines': dict(color='#f2a600', label='lines'),
    'dots': dict(color='#ee7fac', label='dots'),
    'rings': dict(color='#008a17', label='rings'),
    'bowtie': dict(color='#6a4ce2', label='bowtie (mean, without 1 nm lines)'),
    'bowtie 1 nm gap': dict(color='#6a4ce2', hatch='////', label='bowtie, 1 nm gap'),
    'bowtie 1 nm lines': dict(color='#6a4ce2', hatch='xxxx', label='bowtie, 1 nm lines in wings'),
    'challenge set': dict(color='#8c8c8c', label='challenge set (mean)'),
}
GROUP_CATEGORIES = {'Held-out layouts': ['lines', 'dots', 'rings', 'challenge set'],
                    'Unseen bowties': ['bowtie', 'bowtie 1 nm gap', 'bowtie 1 nm lines', 'challenge set'],
                    'Process shift': ['lines', 'dots', 'rings', 'challenge set']}


def category_bars(cases):
    """{condition: [(category, mean IoU, n runs)]}. Means over all our runs of a category, whatever produced
    them (notebook, run_bo.py, dashboard); the bowtie mean includes the 1 nm-gap runs and leaves out the bowtie
    with 1 nm lines in its wings; the challenge set is the mean over its layouts."""
    out = {}
    for cond, cats in GROUP_CATEGORIES.items():
        bars = []
        for cat in cats:
            members = ('bowtie', 'bowtie 1 nm gap') if cat == 'bowtie' else (cat,)
            rows = [r for r in cases if r['condition'] == cond and r['category'] in members]
            if rows:
                n = sum(r['n'] for r in rows)
                bars.append((cat, sum(r['IoU'] * r['n'] for r in rows) / n, len(rows) if cat != 'challenge set' else n))
        out[cond] = bars
    return out


def _style(ax, title=None, subtitle=None, fs=1.0, lift=0.0):
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color('#c2c2c2')
    ax.tick_params(axis='y', length=0, labelsize=8.5 * fs, labelcolor=INK2)
    if title:
        ax.text(0, 1.22 + lift, title, transform=ax.transAxes, fontsize=12.5 * fs, fontweight='bold', color=INK, va='bottom')
    if subtitle:
        ax.text(0, 1.15 + lift, subtitle, transform=ax.transAxes, fontsize=9 * fs, color=INK2, va='bottom')


def _legend(ax, ncol, fs=1.0):
    ax.legend(ncol=ncol, loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9 * fs,
              handlelength=1.0, handleheight=1.0, columnspacing=1.2, handletextpad=0.4, borderaxespad=0.2)


def draw_unet_panel(ax, acc, fs=1.0):
    """Panel A: U-Net vs twin IoU per challenge condition, bars = data split."""
    vals = {(r['condition'], r['split']): float(r['IoU']) for r in acc}
    width = 0.28
    for j, sp in enumerate(SPLITS):
        xs = np.arange(len(CONDITIONS)) + (j - 1) * width
        ys = [vals[(c, sp)] for c in CONDITIONS]
        ax.bar(xs, ys, width=width, color=SPLIT_COLORS[sp], edgecolor='white', linewidth=1.2 * fs,
               label=SPLIT_NAMES[sp], zorder=2)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.015, f'{y:.3f}', ha='center', va='bottom', fontsize=7.2 * fs, color=INK,
                    rotation=90 if fs < 0.8 else 0)
    ax.set_xticks(np.arange(len(CONDITIONS)))
    ax.set_xticklabels([c.replace(' ', '\n', 1) for c in CONDITIONS], fontsize=10 * fs, color=INK, fontweight='bold')
    ax.tick_params(axis='x', length=0, pad=4)
    ax.set_ylabel('Mean IoU (U-Net vs twin)', fontsize=9 * fs, color=INK2)
    _legend(ax, 3, fs)


def draw_bo_panel(ax, cases, fs=1.0, legend_ncol=4):
    """Panel B: mean IoU per target category, grouped by challenge condition; colour = category."""
    bars, x, centres = category_bars(cases), 0.0, []
    for cond in CONDITIONS:
        start = x
        for cat, iou, n in bars[cond]:
            st = CATEGORY_STYLE[cat]
            ax.bar(x, iou, width=0.86, color=st['color'], hatch=st.get('hatch'), edgecolor='white',
                   linewidth=1.0 * fs, zorder=2)
            ax.text(x, iou + 0.015, f'{iou:.3f}', ha='center', va='bottom', fontsize=7.2 * fs, color=INK)
            x += 1
        centres.append((start + x - 1) / 2)
        x += 0.8
    ax.set_xticks(centres)
    ax.set_xticklabels(CONDITIONS, fontsize=10 * fs, color=INK, fontweight='bold')
    ax.tick_params(axis='x', length=0, pad=4)
    ax.set_xlim(-0.7, x - 0.8 - 0.3)
    ax.set_ylabel('IoU (twin pattern vs target)', fontsize=9 * fs, color=INK2)
    import matplotlib.patches as mpatches
    handles = [mpatches.Patch(facecolor=CATEGORY_STYLE[c]['color'], hatch=CATEGORY_STYLE[c].get('hatch'),
                              edgecolor='white', label=CATEGORY_STYLE[c]['label'])
               for c in ('lines', 'dots', 'rings', 'challenge set', 'bowtie', 'bowtie 1 nm gap', 'bowtie 1 nm lines')]
    ax.legend(handles=handles, ncol=legend_ncol, loc='lower left', bbox_to_anchor=(0, 1.0), frameon=False,
              fontsize=8.2 * fs, handlelength=1.6, handleheight=1.1, columnspacing=1.2, handletextpad=0.4,
              borderaxespad=0.2)


def plot():
    import textwrap

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.family': 'DejaVu Sans'})
    acc = list(csv.DictReader(open(OUT / 'unet_accuracy.csv')))
    bench = [r for r in csv.DictReader(open(CHALLENGE_CSV))] + bo_rows()
    means = {(c, m): [float(r['IoU']) for r in bench if r['split'] == c and r['method'] == m]
             for c in CONDITIONS for m in METHODS}
    cases = our_bo_cases()
    ns = [int(r['n']) for r in acc]
    n_bo = sum(r['n'] for r in cases if r['source'] == 'Benchmark set' and r['condition'] != 'Process shift')

    # Combined two-panel figure.
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={'width_ratios': [4, 6], 'wspace': 0.14})
    fig.subplots_adjust(left=0.05, right=0.99, top=0.68, bottom=0.25)
    draw_unet_panel(axes[0], acc)
    _style(axes[0], 'A  U-Net surrogate vs digital twin', 'IoU of predicted vs twin-developed pattern, per data split',
           lift=0.07)
    draw_bo_panel(axes[1], cases, legend_ncol=4)
    _style(axes[1], 'B  Our U-Net BO runs',
           'Mean IoU of the digital-twin pattern vs target, per target category (higher is better)', lift=0.07)
    note = ('Conditions as in the challenge (slide 8). Panel B: each bar is the mean over all our BO runs of that category '
            '(notebook, command line and dashboard); the bowtie mean leaves out the bowtie with 1 nm lines in its wings. '
            'Our runs optimise dose and process; process shift scores the held-out designs after core +0.25 nm, '
            'gain x0.87 and drift +(2, 1) px are applied to their BO process. Challenge set: the slide 8 layouts '
            f'(12 held-out, 8 bowties; {n_bo}/20 done), dose planned at the nominal process and scored with the '
            'challenge shift. '
            f'Panel A: 300 dose maps per split and condition, mean over the {min(ns)} to {max(ns)} with a developed '
            'pattern (bowtie never in training).')
    fig.text(0.05, 0.015, textwrap.fill(note, 215), fontsize=7.6, color=INK2, va='bottom')
    fig.savefig(OUT / 'iou_benchmark.png', dpi=160)
    plt.close(fig)

    # Report versions (no titles or notes: the LaTeX caption carries them).
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    fig.subplots_adjust(left=0.15, right=0.99, top=0.86, bottom=0.17)
    draw_unet_panel(ax, acc, fs=0.72)
    _style(ax, fs=0.72)
    ax.set_ylim(0, 1.2)
    fig.savefig(OUT / 'fig_unet_conditions.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    fig.subplots_adjust(left=0.065, right=0.995, top=0.80, bottom=0.12)
    draw_bo_panel(ax, cases, fs=0.78, legend_ncol=4)
    _style(ax, fs=0.78)
    fig.savefig(OUT / 'fig_bo_conditions.png', dpi=300, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)

    summary_table(bench)
    print('Saved', OUT / 'iou_benchmark.png', OUT / 'fig_unet_conditions.png', OUT / 'fig_bo_conditions.png')
    summary = {'unet_accuracy': acc,
               'challenge_methods': {c: {k: (float(np.mean(means[(c, k)])) if means[(c, k)] else None) for k in METHODS}
                                     for c in CONDITIONS},
               'our_bo_cases': cases,
               'unet_bo_mean_seconds': float(np.mean([r['ms'] for r in bo_rows()]) / 1e3) if bo_rows() else None}
    (OUT / 'iou_benchmark.json').write_text(json.dumps(summary, indent=2))
    with open(OUT / 'benchmark_with_unet_bo.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['split', 'family', 'seed', 'method', 'ms', 'mean_dose', 'IoU', 'Dice', 'edge_nm'])
        w.writeheader()
        w.writerows(bench)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('step', choices=['bo', 'accuracy', 'plot', 'all'])
    args = ap.parse_args()
    if args.step in ('bo', 'all'):
        run_bo_plans()
    if args.step in ('accuracy', 'all'):
        unet_accuracy()
    if args.step in ('plot', 'all'):
        plot()
