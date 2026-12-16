# U-Net surrogate + Bayesian optimisation for TwinLitho

1. **Train a U-Net** to predict the soft developed map
   `expit(contrast·(exposure − 1))` from the exposure image and the resist contrast.
2. **Use it as the BO surrogate** to find the uniform dose level and process
   parameters that maximise soft IoU with a target mask, with Expected Improvement (EI).

Environment: the `twinlitho` conda environment. Run every script from inside this folder.

```bash
conda activate twinlitho
python physics.py          # check: batched simulator == notebook simulator
python train_unet.py       # generate data, train, then test (test + unseen bowties)
python evaluate_unet.py    # re-run testing on a saved checkpoint
python run_bo.py           # Bayesian optimisation (see --help)
```

## Pipeline

```
design x = (dose, core, halo, fraction, gain, dx, dy, contrast)
      │  dose map = dose × target                      (uniform dose pattern)
      ▼
TwinLitho forward model ──► exposure (80×80) ──► viridis RGB (3×80×80) ─┐
                                     │           contrast channel (1×80×80) ┴► U-Net ──► soft map (1×80×80)
                                     │
                                     └──► expit(contrast·(exposure − 1)) = physics soft map (label / ground truth)
```

* **Input (4 channels).** Exposure is a scalar field. It becomes 3 RGB channels
  through the viridis colormap with a **fixed** range of 0–5, so a given colour
  always means the same exposure. The exposure-building parameters are not
  separate inputs, because they already shape the image. `contrast` acts after
  exposure, so it is added as a 4th channel filled with contrast scaled to [0, 1].
* **Output (1 channel).** The logit of the soft developed map; the map is
  sigmoid(logit). Thresholding the map at 0.5 gives the hard mask (exposure ≥ 1).
* **Training data.** Random layouts (lines, dots, rings) with dose and process
  parameters drawn uniformly over the bounds below. The test split uses new
  layouts of the same families; the `unseen` split uses bowties only.

## Design variables and bounds (`design_space.py`)

| Variable | Notebook value | BO / training range | Tolerance ± (process variation) |
|---|---|---|---|
| dose (uniform level) | 1.6 | 0.5 – 4.0 | 0 (exact) |
| core σ (nm) | 1.1 | 0.5 – 2.0 | 0.15 |
| halo σ (nm) | 13 | 8 – 22 | 1.5 |
| fraction | 0.18 | 0.05 – 0.35 | 0.03 |
| gain | 1.0 | 0.8 – 1.2 | 0.05 |
| dx (px) | 2 | −4 – 4 | 1 |
| dy (px) | −1 | −4 – 4 | 1 |
| contrast | 12 | 8 – 20 | 2 |

## Objective: soft IoU

`softIoU = Σ min(p, t) / Σ max(p, t)`, where p is the soft developed map and t is the binary target.
A hard IoU (thresholding at 0.5) cannot depend on contrast, because the soft map
crosses 0.5 exactly where exposure = 1. Soft IoU also rewards sharp edges, so
contrast affects the objective. The BO minimises `1 − softIoU`. The hard-mask
IoU and edge error are reported as well.

## How the BO gets its uncertainty (no Gaussian process)

For each candidate design, the process parameters are perturbed within the tolerances: K = 17 samples (the setpoint plus 8 antithetic ± pairs, so the variation is symmetric about the setpoint and the optimiser cannot exploit a lopsided random draw).
The U-Net predicts all K masks in one GPU batch, giving K values of `1 − softIoU`:

* **μ** = mean of these values (expected performance under process variation)
* **σ** = their standard deviation (the uncertainty)

Then `EI = (f_best − μ − ξ)·Φ(z) + σ·φ(z)`, with `z = (f_best − μ − ξ)/σ`.

Each iteration scores a pool of 512 candidates by EI. Half are Sobol points over
the whole space and half are local moves around the current best. The candidate
with the highest EI is then **verified with the physics simulator**, which supplies
`f_best`. Use `--observer unet` for a pure surrogate run, with no physics in the loop.

## Files

| File | Purpose |
|---|---|
| `config.py` | Paths, grid, colour encoding, split sizes, BO defaults |
| `twinlitho_sim.py` | Simulator copied from TwinLitho_Challenge.ipynb (code cell 2) |
| `physics.py` | Batched GPU forward model, verified against the original |
| `design_space.py` | Parameter bounds and tolerances; unit-cube ↔ physical mapping |
| `encoding.py` | Exposure → RGB, plus the contrast channel |
| `dataset.py` | Synthetic data generation and caching (`data/`); torch Dataset |
| `unet.py` | U-Net from UNET.ipynb (4-channel input, 1-channel output) |
| `seg_metrics.py` | BCE + Dice loss (soft targets), soft IoU, hard IoU and Dice |
| `train_unet.py` | Training with best-validation checkpointing |
| `evaluate_unet.py` | Test and unseen-family evaluation, example figures |
| `surrogate.py` | U-Net and physics soft-development models; robust soft-IoU objective (μ, σ) |
| `bayes_opt.py` | Expected Improvement and the BO loop |
| `run_bo.py` | Command-line entry point; verification against physics; plots |
| `plotting.py` | Figures |

Outputs: `checkpoints/unet_best.pth`, `results/unet_training/`,
`results/unet_eval/`, `results/bo/<family>_<seed>/`.
