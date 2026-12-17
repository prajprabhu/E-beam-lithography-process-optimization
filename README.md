# E-beam lithography process optimisation: U-Net surrogate + Bayesian optimisation

Inverse design of a **non-uniform electron-beam dose map**, plus the process settings,
for the TwinLitho digital twin. A U-Net learns the digital twin. Bayesian optimisation
(Expected Improvement) then searches over **every dose pixel**, guided by U-Net gradients.

<p align="center">
  <img src="docs/images/dashboard_bowtie_twin_check.png" width="100%"
       alt="Digital-twin check of the BO-optimised dose map for a bowtie with a 1 nm tip gap: target, dose map, exposure, developed pattern (IoU 0.992) and U-Net prediction">
  <br><em>Bowtie with a 1 nm tip gap, optimised in the interactive dashboard. The digital twin
  reproduces the target with IoU 0.992 and Dice 0.996 (0 extra pixels, 7 missing).</em>
</p>

## Why a U-Net instead of a Gaussian process?

With one dose per target pixel, the search space has **485 to 1627 dimensions**. A
Gaussian-process BO with ~56 evaluations cannot model such a space, and its cost grows
as O(N³). Here a U-Net trained on the digital twin replaces the GP:

* it carries the physics (expose → scatter → develop) into every prediction;
* it is **smooth in the dose**, by design:
  * soft labels and a BCE loss;
  * an interpolated colour encoding;
  * continuous process channels.

  The EI gradient with respect to *all* pixels therefore costs one backward pass. Scoring
  256 candidates takes about 1.3 s, and one gradient step over 6936 doses about 0.11 s.
  A full BO run takes about 5 min on one GPU;
* uncertainty comes from **process variation**, not from a GP posterior. The U-Net
  predicts 17 perturbed process settings in one batch, which gives a mean μ and a
  standard deviation σ for EI.

<p align="center">
  <img src="docs/images/twin_steps.png" width="85%"
       alt="Digital twin steps for uniform and non-uniform dose maps: dose, scattering, exposure, soft and hard development">
  <br><em>The digital twin, step by step: dose D → scattered dose K∗D → exposure E → developed resist.</em>
</p>

## Results

**U-Net vs. digital twin** (held-out data):

| Split | Soft IoU | Hard IoU |
|---|---|---|
| Validation | 0.939 | 0.945 |
| Test (lines, dots, rings) | 0.937 | 0.938 |
| Unseen family (bowties) | 0.955 | 0.944 |

**BO-optimised designs, checked with the digital twin:**

| Target | IoU | Dice | Edge error (nm) | Notebook baseline IoU |
|---|---|---|---|---|
| Lines | 1.000 | 1.000 | 0.000 | 0.11 |
| Dots | 0.994 | 0.997 | 0.005 | 0.00 |
| Rings | 0.950 | 0.974 | 0.052 | 0.00 |
| Bowtie (unseen family) | 0.995 | 0.998 | 0.009 | 0.65 |
| Bowtie, 1 nm tip gap | 0.992 | 0.996 | 0.012 | – |

**Challenge test layouts** (slide 8 conditions, page 11 metrics). Here only the dose is
optimised, with the process fixed at the nominal setting:

| Condition | Best challenge baseline IoU | U-Net BO IoU | U-Net BO Dice | Contour dist. (nm) | Time / layout |
|---|---|---|---|---|---|
| Held-out layouts (n = 12) | 0.320 (Physics 35) | **0.492** | 0.624 | 0.68 | ≈ 5.6 min |
| Unseen bowties (n = 8) | 0.795 (Physics 35) | **0.902** | 0.949 | 0.26 | ≈ 5.4 min |
| Process shift (n = 12) | 0.097 (ML) | **0.213** | 0.315 | 1.16 | ≈ 5.6 min |

U-Net BO is the most accurate method under every condition. It is also far slower: the
baselines take at most 50 ms per layout.

<p align="center"><img src="docs/images/bo_conditions.png" width="100%" alt="Digital-twin IoU of all BO runs in the three challenge conditions"></p>

Every design is also exported in the challenge's TwinLitho v2 JSON format
(inverse / forward / drive / virtual recipe), and the reload is checked against the pattern.
The full write-up is in [`report/report.pdf`](report/report.pdf).

## Quick start

Requirements: Python 3.12, PyTorch (CUDA recommended), NumPy, SciPy, Matplotlib.
The code was developed in a conda environment called `twinlitho`.

Run every command from the project root:

```bash
conda activate twinlitho

python -m twinlitho.batch            # check: batched GPU simulator == notebook simulator
python -m unet.train                 # generate synthetic data, train, test  -> unet/checkpoints/unet_best.pth
python -m unet.evaluate              # re-test a saved checkpoint
python -m bo.run_bo --help           # Bayesian optimisation from the command line
python -m bo.app                     # interactive dashboard (below)
python -m bo.challenge_benchmark all # U-Net accuracy and BO on the challenge test conditions
```

Model weights (`*.pth`) and cached datasets are not in the repository. Run
`python -m unet.train` once to create them.

The four packages can also be used from Python:

```python
from twinlitho import Process, TwinLitho            # digital twin
from unet import load_unet, UNetDevelopModel         # U-Net surrogate
from bo import ImageBO, ProcessSpace                 # Bayesian optimisation
from dataset import challenge_targets, bowtie_lines  # targets and datasets

exposure = TwinLitho(Process(dx=2, dy=-1)).forward(dose_map)
```

## Interactive BO dashboard

```bash
python -m bo.app                                 # http://localhost:8050
python -m bo.app --port 8080 --host 0.0.0.0      # other port / reachable from another machine
```

The dashboard uses only the Python standard library on top of the project code. It loads
the U-Net once, then lets you:

1. **Pick a target**:
   * a library layout (lines, dots, rings or bowtie, plus a seed);
   * a centred bowtie with a chosen tip gap, its wings solid or filled with lines of a
     chosen width and spacing;
   * an uploaded image or `.npy` mask, resized to 80 × 80 px and thresholded, with an
     optional invert.
2. **Set the BO parameters**: initial designs, iterations, pool size, gradient refinement,
   process samples K, tolerance scale, ξ, observer (physics twin or U-Net), and seed. You
   can also pin dx = dy = 0.
3. **Watch it run live.** The panels below come from the 1 nm-gap bowtie run above
   (16 initial designs + 40 EI iterations, about 7 min).

**Convergence:** each evaluation's observed 1 − soft IoU, the best so far, and the U-Net
mean ± std. The first gradient-refined EI pick (evaluation 17) reaches the final optimum.
Click a point to inspect that design.

<p align="center"><img src="docs/images/dashboard_bowtie_convergence.png" width="60%" alt="BO convergence for the 1 nm-gap bowtie"></p>

**Acquisition function, per iteration:**
* the chosen dose map;
* ∂ log EI / ∂ dose for each pixel (red: more dose raises EI);
* EI over a 2-D slice of any two process parameters;
* the candidate pool in μ–σ space, coloured by EI.

<p align="center"><img src="docs/images/dashboard_bowtie_acquisition.png" width="100%" alt="Acquisition panels: dose map, EI gradient, EI process slice, candidate pool"></p>

**Digital-twin check** of the best or selected design: target, dose map, twin exposure,
the developed pattern with extra and missing pixels marked, and the U-Net prediction
(top of this page).

When a run finishes (or after **Stop**), the dashboard saves the following to
`results/bo_app/<run>/`:
* the PNGs;
* `summary.json`;
* `best_dose_map.npz`;
* the TwinLitho v2 JSON files.

## Repository layout

```
twinlitho/            digital twin
  sim.py                reference model from the challenge notebook (Process, TwinLitho, geometry, metrics)
  batch.py              batched GPU forward model, verified against sim.py
  v2.py, export.py      challenge v2.0 engine; export to the challenge JSON format
unet/                 U-Net surrogate
  model.py, encoding.py 10-channel U-Net (viridis dose RGB + 7 process channels)
  train.py, evaluate.py training, testing and validation
  surrogate.py          U-Net as the BO surrogate: robust soft-IoU objective (mu, sigma, gradients)
  checkpoints/ data/ results/   weights, cached datasets, training and evaluation outputs
bo/                   Bayesian optimisation
  design_space.py       process bounds and tolerances, dose-map generator
  bayes_opt.py          EI with gradient refinement (ImageBO)
  run_bo.py, run_bo.ipynb   BO runs per geometry family, 1 nm-gap bowtie cases
  app.py                interactive dashboard
  challenge_benchmark.py    U-Net accuracy and BO on the challenge test conditions
dataset/              datasets and targets
  synthetic.py          synthetic train / val / test / unseen splits for the U-Net
  targets.py            BO targets: library layouts, bowtie with a set gap, uploads
  challenge.py          the challenge's 20 benchmark layouts and its three conditions
results/              BO results (run_bo, notebook, dashboard, challenge benchmark)
Challenge_statement/  challenge notebook, slides, and the results the notebook writes
report/               report.tex / report.pdf, make_figures.py
docs/                 METHODS.md (method in full), README images
```

For the method in full (inputs, bounds, tolerances, the objective, the BO loop and the
outputs), see [`docs/METHODS.md`](docs/METHODS.md).
