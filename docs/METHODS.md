# U-Net surrogate + Bayesian optimisation of a dose image for TwinLitho

1. **Train a U-Net** to predict the soft developed map
   `expit(contrast·(exposure − 1))` directly from a **non-uniform dose map**
   (RGB image) and the 7 process parameters.
2. **Use it as the BO surrogate** to find the dose image (one dose in [0, 4]
   per target pixel) and the process parameters that maximise soft IoU with a
   target mask, with Expected Improvement (EI). Because the U-Net is
   differentiable, EI is also maximised by gradient ascent pixel by pixel.

Environment: the `twinlitho` conda environment. Run every command from the **`code/` folder**;
each script is a module of one of the four packages (`twinlitho`, `unet`, `bo`, `dataset`).
The dashboard can also be started with `launch_app.sh` / `launch_app.bat` in the repository root.

```bash
conda activate twinlitho
cd code
python -m twinlitho.batch           # check: batched simulator == notebook simulator (non-uniform doses)
python -m unet.train                # generate data, train, then test (test + unseen bowties)
python -m unet.evaluate             # re-run testing on a saved checkpoint
python -m bo.run_bo                 # Bayesian optimisation (see --help); bo/run_bo.ipynb runs all 4 families
python -m bo.app                    # interactive dashboard at http://localhost:8050 (see below)
python -m bo.challenge_benchmark all    # U-Net accuracy and BO on the challenge's test conditions
python -m twinlitho.export --missing-only   # challenge JSON for every saved BO result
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

## Design variables and bounds (`bo/design_space.py`)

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

## BO over an image (`bo/bayes_opt.py`)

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

| Module | File | Purpose |
|---|---|---|
| `code/twinlitho` | `config.py` | Grid (size, pitch, dose cap, threshold), process-parameter order, project paths |
| | `sim.py` | Reference simulator copied from the challenge notebook (code cell 2): `Process`, `TwinLitho`, `geometry`, `metrics` |
| | `batch.py` | Batched GPU forward model for any dose maps, verified against `sim.py` |
| | `v2.py` | TwinLitho v2.0 engine, copied verbatim from the challenge notebook (cell 24) |
| | `export.py` | Writes a BO design in the challenge JSON format (inverse / forward / drive / virtual_recipe .json + recipe .csv) |
| `code/unet` | `config.py` | Colour encoding, channels, checkpoint and result paths |
| | `model.py` | U-Net (10-channel input, 1-channel output), the (dose, process) wrapper, `load_unet` |
| | `encoding.py` | Differentiable dose → RGB, plus the process channels |
| | `metrics.py` | BCE loss (soft targets), soft IoU, hard IoU and Dice |
| | `surrogate.py` | U-Net and physics soft-development models; robust soft-IoU objective (μ, σ, gradients) |
| | `train.py` | Training with best-validation checkpointing |
| | `evaluate.py` | Test and unseen-family evaluation, example figures |
| | `plotting.py` | Training and evaluation figures |
| `code/bo` | `config.py` | BO defaults |
| | `design_space.py` | Process bounds and tolerances; dose-map generator; unit-cube ↔ physical mapping |
| | `bayes_opt.py` | Expected Improvement and the image BO loop with gradient refinement |
| | `run_bo.py` | Command-line entry point; verification against the physics twin; plots; JSON export |
| | `run_bo.ipynb` | One BO run per geometry family, checked with the reference model; 1 nm-gap bowtie and bowtie of 1 nm lines |
| | `app.py` | Interactive BO dashboard (local web app, standard library only) |
| | `challenge_benchmark.py` | U-Net accuracy per condition and split; BO on the 20 challenge layouts; page 11 metrics; figures |
| | `plotting.py` | BO figures |
| `code/dataset` | `config.py` | Split sizes, seeds, cache folder |
| | `synthetic.py` | Synthetic data generation and caching (`code/unet/data/`); torch Dataset |
| | `targets.py` | BO targets: library families, centred bowtie with a set gap (optionally line-filled wings), uploaded images / .npy |
| | `challenge.py` | The challenge benchmark set: 20 layouts, three conditions, nominal and shifted processes |

Outputs:
* U-Net: `code/unet/checkpoints/unet_best.pth`, `code/unet/data/` (cached splits), `code/unet/results/unet_training/`, `code/unet/results/unet_eval/`.
* BO: `results/bo/<family>_<seed>/`, `results/bo_notebook/`, `results/bo_app/<run>/` (each with `twinlitho_json/`),
  `results/challenge_benchmark/`.
* Challenge notebook: `Challenge_statement/Baseline_results/`.

## Interactive dashboard (`bo/app.py`)

`python -m bo.app` loads the U-Net once and serves a page at http://localhost:8050 (`--port`, `--host`).

* **Target**: a library layout (family + seed), a centred bowtie with a chosen tip gap (wings solid or filled with
  lines of chosen width / space), or an uploaded image or `.npy` mask (resized to 80 × 80 px, thresholded, optional invert).
* **Run BO** with the usual settings (initial designs, iterations, pool size, refinement, K, tolerance scale, ξ,
  observer, seed, optional dx = dy = 0). The page refreshes live:
  * convergence: observed 1 − soft IoU, best so far, U-Net mean ± std (click a point to inspect that design);
  * acquisition function per iteration: chosen dose map, ∂ log EI / ∂ dose per pixel, EI over a 2-D slice of any
    two process parameters, and the candidate pool (μ vs σ coloured by EI);
  * digital-twin check of the best or selected design (target, dose, exposure, hard pattern with extra / missing
    pixels, U-Net prediction).
* At the end of a run (or after Stop) the PNGs, `summary.json` and `best_dose_map.npz` are saved to `results/bo_app/<run>/`, with the TwinLitho JSON files in `twinlitho_json/`.

