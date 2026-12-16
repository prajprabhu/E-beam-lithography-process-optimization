"""Developed-map predictors and the probabilistic objective used by Bayesian optimisation.

Two interchangeable models share one interface,
``developed(target, params) -> (B, H, W) float tensor in [0, 1]``:
  * UNetDevelopModel    : exposure -> (RGB + contrast) -> trained U-Net -> sigmoid
                          (the surrogate)
  * PhysicsDevelopModel : expit(contrast * (exposure - 1)) (ground truth,
                          used to verify BO picks)

RobustIoUObjective turns either one into the BO objective

    f(x) = 1 - softIoU(developed(x + process variation), target)

softIoU = sum(min) / sum(max) rewards both correct placement and sharp edges,
which is how contrast enters the objective (an ordinary IoU at the 0.5
threshold would be independent of contrast).

For a design x (dose level + process setpoint) it draws K process-parameter
perturbations within each ParamSpec.tolerance, predicts K developed maps and
returns the mean and standard deviation of f over them. The mean is the
expected performance under process variation; the standard deviation is the
uncertainty used by Expected Improvement. The same K perturbation offsets are
reused for every design (common random numbers).
"""
import numpy as np
import torch

from design_space import clip_full, matrix_to_dict
from encoding import encoding_spec, make_unet_input
from seg_metrics import soft_iou_against_target


class PhysicsDevelopModel:
    """Ground-truth soft development from the TwinLitho forward model."""
    name = 'physics'

    def __init__(self, simulator):
        self.sim = simulator

    def developed(self, target, params):
        exposure = self.sim.exposure(target, params)
        return self.sim.develop_soft(exposure, params['contrast']).float()


class UNetDevelopModel:
    """U-Net surrogate: predicts the soft developed map from exposure image + contrast."""
    name = 'unet'

    def __init__(self, model, checkpoint, simulator, batch_size=1024):
        trained, current = checkpoint.get('encoding', {}), encoding_spec()
        if trained != current:
            raise ValueError(f'Checkpoint was trained with encoding {trained}, config has {current}')
        self.model = model.eval()
        self.sim = simulator
        self.batch_size = batch_size
        self.device = next(model.parameters()).device

    @torch.no_grad()
    def developed(self, target, params):
        exposure = self.sim.exposure(target, params)
        contrast = np.atleast_1d(params['contrast'])
        out = []
        for start in range(0, len(exposure), self.batch_size):
            sl = slice(start, start + self.batch_size)
            inputs = make_unet_input(exposure[sl], contrast[sl]).to(self.device)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                                enabled=self.device.type == 'cuda'):
                logits = self.model(inputs)
            out.append(torch.sigmoid(logits[:, 0].float()))
        return torch.cat(out)


class RobustIoUObjective:
    """Mean and std of 1 - soft IoU under process variation for batches of designs."""

    def __init__(self, develop_model, space, target, offsets):
        self.develop_model = develop_model
        self.space = space
        self.offsets = np.asarray(offsets)                 # (K, n_params), row 0 = zeros
        self.target_np = np.asarray(target, dtype=float)
        self.n_calls = 0                                   # number of designs evaluated

    def evaluate_full(self, full):
        """full: (n, n_params) setpoints -> mean (n,), std (n,), samples (n, K) of 1 - soft IoU."""
        full = np.atleast_2d(full)
        n, k = len(full), len(self.offsets)
        perturbed = clip_full(full[:, None, :] + self.offsets[None, :, :]).reshape(n * k, -1)
        maps = self.develop_model.developed(self.target_np, matrix_to_dict(perturbed))
        target = torch.as_tensor(self.target_np, device=maps.device)
        f = (1 - soft_iou_against_target(maps, target)).reshape(n, k).cpu().numpy()
        self.n_calls += n
        return f.mean(1), f.std(1), f

    def evaluate(self, x_free):
        """Same as evaluate_full, for free-parameter vectors of the DesignSpace."""
        return self.evaluate_full(self.space.to_full(x_free))
