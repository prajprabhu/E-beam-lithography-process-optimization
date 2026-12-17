# U-Net surrogate + Bayesian optimisation of a dose image for TwinLitho

1. **Train a U-Net** to predict the soft developed map
   `expit(contrast·(exposure − 1))` directly from a **non-uniform dose map**
   (RGB image) and the 7 process parameters.
2. **Use it as the BO surrogate** to find the dose image (one dose in [0, 4]
   per target pixel) and the process parameters that maximise soft IoU with a
   target mask, with Expected Improvement (EI). Because the U-Net is
   differentiable, EI is also maximised by gradient ascent pixel by pixel.

Environment: the `twinlitho` conda environment. Run every script from inside this folder.

```bash
conda activate twinlitho
python physics.py          # check: batched simulator == notebook simulator (non-uniform doses)
python train_unet.py       # generate data, train, then test (test + unseen bowties)
python evaluate_unet.py    # re-run testing on a saved checkpoint
python run_bo.py           # Bayesian optimisation (see --help); run_bo.ipynb runs all 4 families
python bo_app.py           # interactive dashboard at http://localhost:8050 (see below)
```

## Pipeline

```
design = (dose map D: 80×80, values 0–4 on target pixels;  process p = core, halo, fraction, gain, dx, dy, contrast)

D ──► viridis RGB, fixed range 0–4 (3×80×80) ─┐
p ──► 7 constant channels scaled to [0, 1]    ┴► U-Net (10 channels in) ──► soft developed map (1×80×80)

label: TwinLitho forward(D, p) = exposure ──► expit(contrast·(exposure − 1))
```

* **Input (10 channels).** The dose map becomes 3 RGB channels through the
  viridis colormap with a **fixed** range of 0–4, so a given colour always means
  the same dose. Each process parameter fills one constant channel, scaled to
  [0, 1] over its bounds. Pitch (0.5 nm) and the dose cap (4) are constants of
  the problem and are not inputs. Every process parameter is an input, so the
  process-variation uncertainty covers all of them.
* **Output (1 channel).** The logit of the soft developed map; the map is
  sigmoid(logit). Thresholding the map at 0.5 gives the hard mask (exposure ≥ 1).
* **Training dose maps.** The target's 1-pixels are filled with doses in [0, 4]:
  `dose = (1 − mix)·base + mix·field`, where `field` is a per-pixel uniform draw
  in [0, 4], optionally Gaussian-smoothed. A quarter of the maps are uniform
  (mix = 0), a quarter are fully random per pixel (mix = 1), the rest are mixtures.
  Process parameters are drawn uniformly over their bounds. Random layouts
  (lines, dots, rings); the `unseen` split uses bowties only.

## Design variables and bounds (`design_space.py`)

| Variable | Notebook value | BO / training range | Tolerance ± (process variation) |
|---|---|---|---|
| dose (per target pixel) | 1.6 (uniform) | 0 – 4 | 0 (exact) |
| core σ (nm) | 1.1 | 0.5 – 2.0 | 0.15 |
| halo σ (nm) | 13 | 8 – 22 | 1.5 |
| fraction | 0.18 | 0.05 – 0.35 | 0.03 |
| gain | 1.0 | 0.8 – 1.2 | 0.05 |
| dx (px) | 2 | −4 – 4 | 1 |
| dy (px) | −1 | −4 – 4 | 1 |
| contrast | 12 | 8 – 20 | 2 |

## Objective: soft IoU

`softIoU = Σ min(p, t) / Σ max(p, t)`, where p is the soft developed map and t
is the binary target. Soft IoU rewards correct placement and sharp edges. The
BO minimises `1 − softIoU`. The hard-mask IoU and edge error are reported too.

## How the BO gets its uncertainty (no Gaussian process)

For each candidate design, all 7 process parameters are perturbed within the
tolerances: K = 17 samples (the setpoint plus 8 antithetic ± pairs). The U-Net
predicts all K maps in one GPU batch, giving K values of `1 − softIoU`:

* **μ** = mean of these values (expected performance under process variation)
* **σ** = their standard deviation (the uncertainty)

Then `EI = (f_best − μ − ξ)·Φ(z) + σ·φ(z)`, with `z = (f_best − μ − ξ)/σ`.

## BO over an image (`bayes_opt.py`)

1. **Starting design:** the notebook setting (uniform 1.6, nominal process) plus
   Sobol points over the dose-map generator (base, mix, smoothing) and the process parameters.
2. **Each iteration:**
   * candidate pool of 256: half random dose images (exploration), half noisy
     copies of the best design, σ = 0.3 dose per pixel (exploitation);
   * EI for every candidate from the U-Net;
   * the 8 best candidates are refined by 60 Adam steps of gradient ascent on
     log EI, through the U-Net, over every dose pixel and the process parameters
     (projected onto the bounds; dx, dy rounded afterwards);
   * the design with the highest EI is **verified with the physics twin**,
     which supplies `f_best`. Use `--observer unet` for a pure surrogate run.

## Files

| File | Purpose |
|---|---|
| `config.py` | Paths, grid, colour encoding, split sizes, BO defaults |
| `twinlitho_sim.py` | Simulator copied from TwinLitho_Challenge.ipynb (code cell 2) |
| `physics.py` | Batched GPU forward model for any dose maps, verified against the original |
| `design_space.py` | Process bounds and tolerances; dose-map generator; unit-cube ↔ physical mapping |
| `encoding.py` | Differentiable dose → RGB, plus the process channels |
| `dataset.py` | Synthetic data generation and caching (`data/`); torch Dataset |
| `unet.py` | U-Net from UNET.ipynb (10-channel input, 1-channel output) and the (dose, process) wrapper |
| `seg_metrics.py` | BCE loss (soft targets), soft IoU, hard IoU and Dice |
| `train_unet.py` | Training with best-validation checkpointing |
| `evaluate_unet.py` | Test and unseen-family evaluation, example figures |
| `surrogate.py` | U-Net and physics soft-development models; robust soft-IoU objective (μ, σ, gradients) |
| `bayes_opt.py` | Expected Improvement and the image BO loop with gradient refinement |
| `run_bo.py` | Command-line entry point; verification against the physics twin; plots |
| `run_bo.ipynb` | One BO run per geometry family, checked with the reference TwinLitho model; 1 nm-gap bowtie and bowtie of 1 nm lines |
| `targets.py` | Target layouts: library families, centred bowtie with a set gap (optionally line-filled wings), uploaded images / .npy |
| `bo_app.py` | Interactive BO dashboard (local web app, standard library only) |
| `twinlitho_v2.py` | TwinLitho v2.0 engine, copied verbatim from TwinLitho_Challenge.ipynb (cell 24) |
| `twinlitho_export.py` | Writes a BO design in the challenge JSON format (inverse / forward / drive / virtual_recipe .json + recipe .csv); `python twinlitho_export.py [--missing-only]` exports every saved BO result (run_bo.py, dashboard, notebook) |
| `plotting.py` | Figures |

Outputs: `checkpoints/unet_best.pth`, `results/unet_training/`,
`results/unet_eval/`, `results/bo/<family>_<seed>/` (with `twinlitho_json/`), `results/bo_notebook/` (with
`twinlitho_json/<design>/`), `results/bo_app/<run>/`.

## Interactive dashboard (`bo_app.py`)

`python bo_app.py` loads the U-Net once and serves a page at http://localhost:8050 (`--port`, `--host`).

* **Target**: a library layout (family + seed), a centred bowtie with a chosen tip gap (wings solid or filled with
  lines of chosen width / space), or an uploaded image or `.npy` mask (resized to 80 × 80 px, thresholded, optional invert).
* **Run BO** with the usual settings (initial designs, iterations, pool size, refinement, K, tolerance scale, ξ,
  observer, seed, optional dx = dy = 0). The page refreshes live:
  * convergence: observed 1 − soft IoU, best so far, U-Net mean ± std (click a point to inspect that design);
  * acquisition function per iteration: chosen dose map, ∂ log EI / ∂ dose per pixel, EI over a 2-D slice of any
    two process parameters, and the candidate pool (μ vs σ coloured by EI);
  * digital-twin check of the best or selected design (target, dose, exposure, hard pattern with extra / missing
    pixels, U-Net prediction).
* At the end of a run (or after Stop) the PNGs, `summary.json` and `best_dose_map.npz` are saved to `results/bo_app/<run>/`.

