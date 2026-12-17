"""Bayesian optimisation of a non-uniform dose IMAGE plus process parameters.

Design variables: one dose value in [0, 4] for every target pixel, and the
7 process parameters (any of them can be held fixed with --fix).
Surrogate: the U-Net, input = RGB dose map + 7 constant process channels.
Objective (minimised): 1 - soft IoU between the soft developed map and the
target, averaged over K process perturbations of ALL process parameters.
Acquisition: Expected Improvement, maximised over a candidate pool and then
by gradient ascent through the U-Net (bayes_opt.py).

Examples
    python -m bo.run_bo                                # lines target, all process parameters free
    python -m bo.run_bo --family bowtie
    python -m bo.run_bo --fix dx=2 --fix dy=-1            # drift is not designable: hold it fixed
    python -m bo.run_bo --observer unet                  # pure surrogate run (no physics in the loop)

Outputs go to results/bo/<family>_<seed>/: history.csv, summary.json,
best_design.npz, convergence.png and result.png, plus twinlitho_json/ with the best design in the
TwinLitho challenge format (inverse.json, forward.json, drive.json, virtual_recipe.json and
virtual_recipe.csv, as written by TwinLitho_Challenge.ipynb; see twinlitho/export.py).
"""
import argparse
import csv
import json

import numpy as np

from bo import plotting
from bo.bayes_opt import ImageBO
from bo.config import (BO_LOCAL_DOSE_SIGMA, BO_LOCAL_PROCESS_SIGMA, BO_N_CANDIDATES, BO_N_INIT, BO_N_ITER,
                       BO_N_REFINE, BO_REFINE_LR, BO_REFINE_STEPS, BO_XI, N_PROCESS_SAMPLES)
from dataset.config import RANDOM_SEED
from twinlitho.config import PITCH, RESULTS_DIR, SIZE
from unet.config import DEFAULT_CHECKPOINT
from bo.design_space import (NOMINAL_DOSE, NOMINAL_PROCESS, PROCESS_NAMES, ProcessSpace, process_dict,
                             process_variation_offsets)
from twinlitho.batch import BatchSimulator, default_device
from unet.surrogate import CONTRAST, PhysicsDevelopModel, RobustIoUObjective, UNetDevelopModel
from twinlitho.export import export_twinlitho, print_export
from twinlitho.sim import geometry, metrics
from unet.model import load_unet


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', default=str(DEFAULT_CHECKPOINT))
    p.add_argument('--family', default='lines', choices=['lines', 'dots', 'rings', 'bowtie'])
    p.add_argument('--geometry-seed', type=int, default=RANDOM_SEED, help='seed of the target layout')
    p.add_argument('--fix', action='append', default=[], metavar='NAME=VALUE',
                   help='hold a process parameter constant (repeatable)')
    p.add_argument('--n-init', type=int, default=BO_N_INIT)
    p.add_argument('--n-iter', type=int, default=BO_N_ITER)
    p.add_argument('--n-candidates', type=int, default=BO_N_CANDIDATES)
    p.add_argument('--n-refine', type=int, default=BO_N_REFINE, help='candidates refined by gradient ascent')
    p.add_argument('--refine-steps', type=int, default=BO_REFINE_STEPS)
    p.add_argument('--refine-lr', type=float, default=BO_REFINE_LR)
    p.add_argument('--n-samples', type=int, default=N_PROCESS_SAMPLES,
                   help='process-variation samples per design (K)')
    p.add_argument('--tolerance-scale', type=float, default=1.0,
                   help='multiplies every ParamSpec.tolerance (0 = no process variation)')
    p.add_argument('--xi', type=float, default=BO_XI)
    p.add_argument('--observer', choices=['physics', 'unet'], default='physics')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def parse_fixed(items):
    fixed = {}
    for item in items:
        name, _, value = item.partition('=')
        if not value:
            raise SystemExit(f'--fix expects NAME=VALUE, got {item!r}')
        fixed[name.strip()] = float(value)
    return fixed


def soft_iou_np(a, b):
    """Soft IoU sum(min)/sum(max) of two NumPy maps in [0, 1]."""
    den = np.maximum(a, b).sum()
    return float(np.minimum(a, b).sum() / den) if den > 0 else 1.0


def twin_check(sim, models, target, offsets, dose, process):
    """Digital-twin verification of one design.

    Returns a dict with the exact setpoint maps and IoUs, plus the mean and std
    of soft IoU under process variation for the physics twin and the U-Net.
    """
    process = np.atleast_2d(process)
    exposure = sim.exposure(dose, process_dict(process))[0]
    soft = sim.develop_soft(exposure, process[:, CONTRAST])[0].cpu().numpy()
    unet_soft = models['unet'].developed(dose[None], process)[0].cpu().numpy()
    hard = metrics(soft >= 0.5, target, PITCH)                # hard mask = soft map >= 0.5
    out = {'exposure': exposure.cpu().numpy(), 'soft': soft, 'unet_soft': unet_soft,
           'setpoint_softIoU': soft_iou_np(soft, target), 'setpoint_hard': hard,
           'unet_vs_physics_softIoU': soft_iou_np(unet_soft, soft)}
    for name, model in models.items():
        m, s, _ = RobustIoUObjective(model, target, offsets).evaluate(dose[None], process)
        out[f'{name}_mean_softIoU'], out[f'{name}_std'] = float(1 - m[0]), float(s[0])
    return out


def main():
    args = parse_args()
    device = default_device()
    sim = BatchSimulator(device=device)
    model, ckpt = load_unet(args.checkpoint, device)
    print(f'Loaded U-Net from {args.checkpoint} (epoch {ckpt["epoch"]}, '
          f'val soft IoU {ckpt["val_metrics"].get("soft_iou", float("nan")):.4f})')

    # ---- problem definition ---------------------------------------------------
    target = geometry(args.family, args.geometry_seed, SIZE, PITCH).astype(float)
    pspace = ProcessSpace(parse_fixed(args.fix))
    offsets = process_variation_offsets(args.n_samples, np.random.default_rng(args.seed),
                                        args.tolerance_scale)
    models = {'unet': UNetDevelopModel(model, ckpt), 'physics': PhysicsDevelopModel(sim)}
    surrogate = RobustIoUObjective(models['unet'], target, offsets)
    observer = RobustIoUObjective(models[args.observer], target, offsets)
    print(f'Design: dose on {int(target.sum())} target pixels + process {pspace.names}; '
          f'fixed: {pspace.fixed or "none"}')
    print(f'Uncertainty: K={args.n_samples} perturbations of all process parameters, '
          f'tolerance scale {args.tolerance_scale}')

    # ---- optimise ---------------------------------------------------------------
    bo = ImageBO(target, pspace, surrogate, observer, n_init=args.n_init, n_iter=args.n_iter,
                 n_candidates=args.n_candidates, n_refine=args.n_refine,
                 refine_steps=args.refine_steps, refine_lr=args.refine_lr,
                 local_dose_sigma=BO_LOCAL_DOSE_SIGMA, local_process_sigma=BO_LOCAL_PROCESS_SIGMA,
                 xi=args.xi, seed=args.seed)
    history = bo.run()

    # ---- verify the best design with the digital twin; compare with the notebook setting ---
    best = history.best_index()
    designs = {
        'Notebook setting': (NOMINAL_DOSE * target, NOMINAL_PROCESS),
        'BO best': (history.dose[best].astype(float), history.process[best]),
    }
    summary = {'family': args.family, 'geometry_seed': args.geometry_seed, 'args': vars(args),
               'best_iteration': best + 1, 'best_process': pspace.to_dict(history.process[best]),
               'designs': {}}
    panels = []
    for name, (dose, process) in designs.items():
        r = twin_check(sim, models, target, offsets, dose, process)
        on = dose[target > 0]
        summary['designs'][name] = {
            'process': pspace.to_dict(process),
            'dose_on_target': {'mean': float(on.mean()), 'std': float(on.std()),
                               'min': float(on.min()), 'max': float(on.max())},
            'twin_setpoint_softIoU': r['setpoint_softIoU'], 'twin_setpoint_hard_mask': r['setpoint_hard'],
            'twin_mean_softIoU_under_variation': r['physics_mean_softIoU'], 'twin_std': r['physics_std'],
            'unet_mean_softIoU_under_variation': r['unet_mean_softIoU'], 'unet_std': r['unet_std'],
            'unet_vs_twin_softIoU': r['unet_vs_physics_softIoU'],
        }
        print(f'{name:17s} | twin soft IoU {r["physics_mean_softIoU"]:.4f} ± {r["physics_std"]:.4f} | '
              f'U-Net {r["unet_mean_softIoU"]:.4f} ± {r["unet_std"]:.4f} | setpoint: soft IoU '
              f'{r["setpoint_softIoU"]:.4f}, hard IoU {r["setpoint_hard"]["IoU"]:.4f}, '
              f'edge {r["setpoint_hard"]["edge_nm"]:.2f} nm | dose {on.mean():.2f} ± {on.std():.2f}')
        panels.append({'title': f'{name} (twin)', 'dose': dose, 'exposure': r['exposure'],
                       'developed': r['soft'], 'iou': r['setpoint_softIoU']})
        if name == 'BO best':
            panels.append({'title': 'BO best (U-Net)', 'dose': dose, 'exposure': r['exposure'],
                           'developed': r['unet_soft'], 'iou': soft_iou_np(r['unet_soft'], target)})
    print('Best process parameters:', summary['best_process'])

    # ---- save -------------------------------------------------------------------
    out_dir = RESULTS_DIR / 'bo' / f'{args.family}_{args.geometry_seed}'
    out_dir.mkdir(parents=True, exist_ok=True)
    h = history.as_dict()
    with open(out_dir / 'history.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['evaluation', 'phase', 'refined', 'mean_dose_on_target', *PROCESS_NAMES,
                    'observed_1-softIoU', 'observed_std', 'unet_mean_1-softIoU', 'unet_std', 'EI'])
        for i in range(len(h['f_obs'])):
            w.writerow([i + 1, h['phase'][i], h['refined'][i], float(h['dose'][i][target > 0].mean()),
                        *np.round(h['process'][i], 6), h['f_obs'][i], h['f_obs_std'][i],
                        h['f_mean'][i], h['f_std'][i], h['ei'][i]])
    np.savez_compressed(out_dir / 'best_design.npz', target=target, dose=history.dose[best],
                        process=history.process[best], process_names=np.array(PROCESS_NAMES))
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    plotting.plot_bo_convergence(h, out_dir / 'convergence.png')
    plotting.plot_bo_result(target, panels, out_dir / 'result.png')

    # ---- TwinLitho challenge JSON (inverse / forward / drive / virtual recipe) ---------------------
    bo_best = summary['designs']['BO best']
    meta = {'family': args.family, 'geometry_seed': args.geometry_seed, 'best_evaluation': best + 1,
            'robust_softIoU_mean': bo_best['twin_mean_softIoU_under_variation'],
            'robust_softIoU_std': bo_best['twin_std'], 'dose_on_target': bo_best['dose_on_target'],
            'picked_by_gradient': bool(h['refined'][best]),
            'digital_twin_best': bo_best['twin_setpoint_hard_mask']}
    exported = export_twinlitho(out_dir / 'twinlitho_json', target, history.dose[best].astype(float),
                                history.process[best], args.family, args.geometry_seed, meta)
    print_export('TwinLitho JSON', exported)
    print(f'Saved results to {out_dir}')


if __name__ == '__main__':
    main()
