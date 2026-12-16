"""Run Bayesian optimisation of uniform dose + process parameters with the U-Net surrogate.

Objective (minimised): 1 - soft IoU between the soft developed map
expit(contrast * (exposure - 1)) and the target mask, averaged over process
variation (equivalently, maximise soft IoU). Soft IoU rewards correct
placement AND sharp edges; the hard-mask IoU/edge error is reported too.
Acquisition: Expected Improvement with the U-Net's mean and std (bayes_opt.py).

Examples
    python run_bo.py                                   # lines target, all 8 variables free
    python run_bo.py --family dots --geometry-seed 7
    python run_bo.py --fix dx=2 --fix dy=-1            # drift is not designable: hold it fixed
    python run_bo.py --observer unet                   # pure surrogate run (no physics in the loop)

Outputs go to results/bo/<family>_<seed>/: history.csv, summary.json,
convergence.png and result.png.
"""
import argparse
import csv
import json

import numpy as np

import plotting
from bayes_opt import ExpectedImprovementBO
from config import (BO_N_CANDIDATES, BO_N_INIT, BO_N_ITER, BO_XI, DEFAULT_CHECKPOINT,
                    N_PROCESS_SAMPLES, PITCH, RANDOM_SEED, RESULTS_DIR, SIZE)
from design_space import PARAM_SPECS, DesignSpace, matrix_to_dict, process_variation_offsets
from physics import BatchSimulator, default_device
from surrogate import PhysicsDevelopModel, RobustIoUObjective, UNetDevelopModel
from twinlitho_sim import geometry, metrics
from unet import load_unet


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', default=str(DEFAULT_CHECKPOINT))
    p.add_argument('--family', default='lines', choices=['lines', 'dots', 'rings', 'bowtie'])
    p.add_argument('--geometry-seed', type=int, default=RANDOM_SEED, help='seed of the target layout')
    p.add_argument('--fix', action='append', default=[], metavar='NAME=VALUE',
                   help='hold a parameter constant (repeatable)')
    p.add_argument('--n-init', type=int, default=BO_N_INIT)
    p.add_argument('--n-iter', type=int, default=BO_N_ITER)
    p.add_argument('--n-candidates', type=int, default=BO_N_CANDIDATES)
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


def exact_setpoint(sim, develop_model, target, full):
    """Exposure and soft developed map at one setpoint without process variation."""
    params = matrix_to_dict(full)
    return (sim.exposure(target, params)[0].cpu().numpy(),
            develop_model.developed(target, params)[0].cpu().numpy())


def soft_iou_np(a, b):
    """Soft IoU sum(min)/sum(max) of two NumPy maps in [0, 1]."""
    den = np.maximum(a, b).sum()
    return float(np.minimum(a, b).sum() / den) if den > 0 else 1.0


def main():
    args = parse_args()
    device = default_device()
    sim = BatchSimulator(device=device)
    model, ckpt = load_unet(args.checkpoint, device)
    print(f'Loaded U-Net from {args.checkpoint} (epoch {ckpt["epoch"]}, '
          f'val soft IoU {ckpt["val_metrics"].get("soft_iou", float("nan")):.4f})')

    # ---- problem definition ---------------------------------------------------
    target = geometry(args.family, args.geometry_seed, SIZE, PITCH)
    space = DesignSpace(parse_fixed(args.fix))
    offsets = process_variation_offsets(args.n_samples, np.random.default_rng(args.seed),
                                        args.tolerance_scale)
    unet_model, phys_model = UNetDevelopModel(model, ckpt, sim), PhysicsDevelopModel(sim)
    surrogate = RobustIoUObjective(unet_model, space, target, offsets)
    observer = RobustIoUObjective(phys_model if args.observer == 'physics' else unet_model,
                                  space, target, offsets)
    print(f'Design variables ({space.dim}): {space.names}; fixed: {space.fixed or "none"}')
    print(f'Uncertainty: K={args.n_samples} process samples, tolerance scale {args.tolerance_scale}')

    # ---- optimise ---------------------------------------------------------------
    bo = ExpectedImprovementBO(space, surrogate, observer, n_init=args.n_init, n_iter=args.n_iter,
                               n_candidates=args.n_candidates, xi=args.xi, seed=args.seed)
    history = bo.run()

    # ---- verify best design against physics and compare with the notebook setpoint ---
    best = history.best_index()
    x_best = history.X[best]
    settings = {
        'Notebook nominal': np.array([[s.nominal for s in PARAM_SPECS]]),
        'BO best': space.to_full(x_best),
    }
    phys_check = RobustIoUObjective(phys_model, space, target, offsets)
    unet_check = RobustIoUObjective(unet_model, space, target, offsets)
    summary = {'family': args.family, 'geometry_seed': args.geometry_seed, 'args': vars(args),
               'best_params': space.to_dict(x_best), 'best_iteration': best + 1, 'settings': {}}
    panels = []
    for name, full in settings.items():
        pm, ps, _ = phys_check.evaluate_full(full)
        um, us, _ = unet_check.evaluate_full(full)
        exposure, phys_soft = exact_setpoint(sim, phys_model, target, full)
        _, unet_soft = exact_setpoint(sim, unet_model, target, full)
        hard = metrics(phys_soft >= 0.5, target, PITCH)        # hard mask = soft map >= 0.5
        summary['settings'][name] = {
            'params': {s.name: float(v) for s, v in zip(PARAM_SPECS, full[0])},
            'physics_mean_softIoU_under_variation': float(1 - pm[0]), 'physics_std': float(ps[0]),
            'unet_mean_softIoU_under_variation': float(1 - um[0]), 'unet_std': float(us[0]),
            'physics_exact_setpoint_softIoU': soft_iou_np(phys_soft, target),
            'physics_exact_setpoint_hard_mask': hard,
            'unet_vs_physics_softIoU': soft_iou_np(unet_soft, phys_soft),
        }
        print(f'{name:17s} | physics soft IoU {1 - pm[0]:.4f} ± {ps[0]:.4f} | '
              f'U-Net soft IoU {1 - um[0]:.4f} ± {us[0]:.4f} | exact setpoint: soft IoU '
              f'{soft_iou_np(phys_soft, target):.4f}, hard IoU {hard["IoU"]:.4f}, edge {hard["edge_nm"]:.2f} nm')
        panels.append({'title': f'{name} (physics)', 'exposure': exposure, 'developed': phys_soft,
                       'iou': soft_iou_np(phys_soft, target)})
        if name == 'BO best':
            panels.append({'title': 'BO best (U-Net)', 'exposure': exposure, 'developed': unet_soft,
                           'iou': soft_iou_np(unet_soft, target)})
    print('Best parameters:', summary['best_params'])

    # ---- save -------------------------------------------------------------------
    out_dir = RESULTS_DIR / 'bo' / f'{args.family}_{args.geometry_seed}'
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / 'history.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['evaluation', 'phase', *space.names, 'observed_1-softIoU', 'observed_std',
                    'unet_mean_1-softIoU', 'unet_std', 'EI'])
        h = history.as_dict()
        for i in range(len(h['f_obs'])):
            w.writerow([i + 1, h['phase'][i], *np.round(h['X'][i], 6), h['f_obs'][i], h['f_obs_std'][i],
                        h['f_mean'][i], h['f_std'][i], h['ei'][i]])
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    plotting.plot_bo_convergence(history.as_dict(), out_dir / 'convergence.png')
    plotting.plot_bo_result(target, panels, out_dir / 'result.png')
    print(f'Saved results to {out_dir}')


if __name__ == '__main__':
    main()
