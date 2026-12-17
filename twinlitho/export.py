"""Write a BO result in the TwinLitho challenge's JSON format (same files as TwinLitho_Challenge.ipynb, §8).

The challenge notebook saves, with its v2.0 engine (twinlitho/v2.py):
    inverse.json          schema TwinLitho.three-modes.v1, workflow 'inverse'  (target + optimised dose)
    forward.json          workflow 'forward'  (the saved dose reloaded and run forward)
    drive.json            workflow 'drive'    (virtual instrument execution of that dose)
    virtual_recipe.json   schema TwinLitho.virtual-recipe.v1 (dwell time per pixel, delivered dose)
    virtual_recipe.csv    the recipe commands as a table

`export_twinlitho` writes the same five files for a U-Net-BO design. The only change is in inverse.json:
the optimised dose is the BO dose map instead of the engine's physics inverse, the score rows are
['Uniform', 'U-Net BO'], and an extra key 'unet_bo' records the BO metadata (all 7 process parameters
including the resist contrast, robust soft IoU, ...). The files load with the challenge's
`load_result` and in the TwinLitho app ("Import TwinLitho JSON").

Mapping to the v2 settings:
  * v2 blurs with an effective core sigma hypot(core, probe_FWHM / 2.3548). The probe FWHM is set to
    its minimum (0.05 nm) and `core` is solved so that the effective core equals the BO core sigma.
  * halo, fraction, gain, dx, dy are copied. v2 develops with the hard threshold E >= 1, so the contrast
    (used only by the soft objective) is kept in 'unet_bo'.
  * The dose is normalised to the threshold dose (300 uC/cm^2); the uniform reference is the notebook
    setting 480 / 300 = 1.6.
  * v2 truncates its Gaussian kernels at the 80 px field, so its scores can differ slightly from the
    reference TwinLitho v1 model used during BO; both are reported.
"""
import json
import math
from pathlib import Path

import numpy as np

from twinlitho import v2
from twinlitho.config import PROCESS_NAMES

PROBE_FWHM_NM = 0.05                 # smallest probe the v2 Settings allow
FWHM_TO_SIGMA = 2.354820045


def v2_settings(process, family='bowtie', seed=2026):
    """TwinLitho v2 Settings reproducing a BO process vector (ordered as PROCESS_NAMES)."""
    p = dict(zip(PROCESS_NAMES, np.asarray(process, float)))
    core = math.sqrt(max(p['core'] ** 2 - (PROBE_FWHM_NM / FWHM_TO_SIGMA) ** 2, 0.1 ** 2))
    return v2.Settings.preset('SEM', 'PMMA/Si', family=family if family in ('lines', 'dots', 'rings', 'bowtie')
                              else 'bowtie', seed=int(seed), dx=int(round(p['dx'])), dy=int(round(p['dy'])),
                              gain=float(p['gain']), core=float(core), halo=float(p['halo']),
                              fraction=float(p['fraction']), probe_fwhm_nm=PROBE_FWHM_NM)


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj


def export_twinlitho(out_dir, target, dose, process, family='bowtie', seed=2026, meta=None,
                     instrument=v2.Instrument()):
    """Write inverse / forward / drive / virtual_recipe JSON (+ recipe CSV) for one BO design.

    target: (80, 80) binary mask; dose: (80, 80) normalised dose map (<= 4); process: 7-vector.
    meta: extra BO information stored under 'unet_bo' in inverse.json.
    Returns a short summary of the v2 scores and recipe diagnostics.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = np.asarray(target, float)
    dose = np.clip(np.asarray(dose, float), 0, v2.CAP) * (target > 0)
    s = v2_settings(process, family, seed)

    # 1. inverse.json: the BO dose map as the optimised dose (same schema as v2.run('inverse')).
    result = v2.run('forward', s, target, dose)
    model = v2.Model(s)
    uniform = model.uniform(target)
    result.update(workflow='inverse', score_names=['Uniform', 'U-Net BO'],
                  scores=[v2.score(v2.develop(model.forward(uniform)), target, uniform), result['scores'][0]])
    result['unet_bo'] = _jsonable({
        'description': 'Dose map and process from Bayesian optimisation with the U-Net surrogate '
                       '(unet_bo). Process ordered as process_names; contrast is used by the soft '
                       'objective only (v2 develops with E >= 1).',
        'process_names': list(PROCESS_NAMES), 'process': np.asarray(process, float),
        'probe_fwhm_nm_for_v2': PROBE_FWHM_NM, **(meta or {})})
    v2.save_json(out_dir / 'inverse.json', result)

    # 2. reload it as the challenge notebook does, then forward and virtual drive.
    s2, t2, d2 = v2.load_result(out_dir / 'inverse.json')
    forward = v2.run('forward', s2, t2, d2)
    assert forward['developed'] == result['developed'], 'reloaded design does not reproduce the pattern'
    drive = v2.run('drive', s2, t2, d2, instrument)
    v2.save_json(out_dir / 'forward.json', forward)
    v2.save_json(out_dir / 'drive.json', drive)
    v2.save_json(out_dir / 'virtual_recipe.json', drive['recipe'])
    v2.save_csv(out_dir / 'virtual_recipe.csv', drive['recipe'])

    names = ('IoU', 'Dice', 'edge_nm', 'mean_dose')
    rec = drive['recipe']
    return {'dir': str(out_dir),
            'uniform': dict(zip(names, result['scores'][0])), 'bo': dict(zip(names, result['scores'][1])),
            'executed': dict(zip(names, drive['scores'][1])),
            'recipe': {k: rec[k] for k in ('rmse', 'estimated_us', 'skipped', 'clipped')} | {
                'n_commands': len(rec['commands'])}}


def print_export(name, r):
    print(f"{name:14s} | v2 IoU uniform {r['uniform']['IoU']:.3f} -> U-Net BO {r['bo']['IoU']:.3f} | "
          f"virtual execution {r['executed']['IoU']:.3f} | recipe {r['recipe']['n_commands']} commands, "
          f"{r['recipe']['estimated_us']:.0f} us, dose RMSE {r['recipe']['rmse']:.4f}, "
          f"skipped {r['recipe']['skipped']}, clipped {r['recipe']['clipped']}")


META_KEYS = ('robust_softIoU_mean', 'robust_softIoU_std', 'best_evaluation', 'picked_by_gradient',
             'digital_twin_best', 'dose_on_target')


def saved_notebook_designs(nb_dir):
    """(name, family, geometry seed, target, dose, process, meta) for every design saved by run_bo.ipynb."""
    nb_dir = Path(nb_dir)
    if (nb_dir / 'summary.json').exists():
        cases = json.loads((nb_dir / 'summary.json').read_text())['cases']
        maps = np.load(nb_dir / 'best_dose_maps.npz')
        for fam, case in cases.items():
            yield (fam, fam, case['geometry_seed'], maps[f'{fam}_target'], maps[f'{fam}_dose_map'],
                   maps[f'{fam}_process'], {k: case[k] for k in META_KEYS if k in case})
    for sub in sorted(p.parent for p in nb_dir.glob('*/best_dose_map.npz')):
        case = json.loads((sub / 'summary.json').read_text())['case']
        z = np.load(sub / 'best_dose_map.npz')
        meta = {k: case[k] for k in META_KEYS if k in case} | {'target_name': sub.name}
        yield sub.name, 'bowtie', 2026, z['target'], z['dose_map'], z['process'], meta


def saved_run_designs(results_dir):
    """(output dir, name, family, seed, target, dose, process, meta) for every saved BO result:
    run_bo.py runs (results/bo/<family>_<seed>/), dashboard runs (results/bo_app/<run>/) and the
    notebook cases (results/bo_notebook/, exported to bo_notebook/twinlitho_json/<case>/)."""
    results_dir = Path(results_dir)
    for d in sorted((results_dir / 'bo').glob('*/best_design.npz')):
        run = d.parent
        summ = json.loads((run / 'summary.json').read_text())
        z, best = np.load(d), summ['designs']['BO best']
        meta = {'family': summ['family'], 'geometry_seed': summ['geometry_seed'],
                'best_evaluation': summ['best_iteration'], 'dose_on_target': best['dose_on_target'],
                'robust_softIoU_mean': best['twin_mean_softIoU_under_variation'],
                'robust_softIoU_std': best['twin_std'], 'digital_twin_best': best['twin_setpoint_hard_mask']}
        yield (run / 'twinlitho_json', run.name, summ['family'], summ['geometry_seed'], z['target'], z['dose'],
               z['process'], meta)
    for d in sorted((results_dir / 'bo_app').glob('*/best_dose_map.npz')):
        run = d.parent
        summ = json.loads((run / 'summary.json').read_text())
        z = np.load(d)
        meta = {k: summ[k] for k in ('target', 'best_evaluation', 'robust_softIoU_mean', 'robust_softIoU_std',
                                    'picked_by_gradient', 'digital_twin_best') if k in summ}
        yield run / 'twinlitho_json', run.name, 'bowtie', 2026, z['target'], z['dose_map'], z['process'], meta
    nb = results_dir / 'bo_notebook'
    for name, family, seed, target, dose, process, meta in saved_notebook_designs(nb):
        yield nb / 'twinlitho_json' / name, name, family, seed, target, dose, process, meta


if __name__ == '__main__':   # export every saved BO result without re-running BO
    import argparse
    from twinlitho.config import RESULTS_DIR
    ap = argparse.ArgumentParser(description='Export saved BO results in the TwinLitho challenge JSON format.')
    ap.add_argument('--missing-only', action='store_true', help='skip results that already have inverse.json')
    args = ap.parse_args()
    for out, name, family, seed, target, dose, process, meta in saved_run_designs(RESULTS_DIR):
        if args.missing_only and (out / 'inverse.json').exists():
            continue
        print_export(name, export_twinlitho(out, target, dose, process, family, seed, meta))
        print(f"{'':14s}   -> {out}")
