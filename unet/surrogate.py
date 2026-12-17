"""Developed-map predictors and the probabilistic objective used by Bayesian optimisation.

Two interchangeable models share one interface,
``developed(dose_maps, process) -> (N, H, W) float tensor in [0, 1]``:
  * UNetDevelopModel    : (RGB dose map + process channels) -> U-Net -> sigmoid.
                          This is the surrogate; it also offers a differentiable
                          path for gradient-based acquisition optimisation.
  * PhysicsDevelopModel : TwinLitho forward model + expit(contrast * (E - 1)),
                          the ground truth used to verify BO picks.

RobustIoUObjective turns a model into the BO objective

    f(dose, process) = 1 - softIoU(developed(dose, process + variation), target)

For each design it perturbs the process parameters K times (setpoint plus
antithetic pairs within each ParamSpec.tolerance) and returns the mean (mu)
and standard deviation (sigma) of f over the K predictions. Because every
process parameter is a U-Net input channel, the uncertainty covers all of
them. The same K offsets are reused for every design (common random numbers).
"""
import numpy as np
import torch

from bo.design_space import PROCESS_HIGH, PROCESS_LOW, clip_process, process_dict
from unet.encoding import encoding_spec
from unet.metrics import soft_iou_against_target

CONTRAST = 6   # column of contrast in the process vector


class PhysicsDevelopModel:
    """Ground-truth soft development from the TwinLitho forward model."""
    name = 'physics'

    def __init__(self, simulator):
        self.sim = simulator

    @torch.no_grad()
    def developed(self, dose, process):
        process = np.atleast_2d(np.asarray(process, dtype=float))
        exposure = self.sim.exposure(np.asarray(dose, dtype=float), process_dict(process))
        return self.sim.develop_soft(exposure, process[:, CONTRAST]).float()


class UNetDevelopModel:
    """U-Net surrogate: soft developed map from (dose map, process vector)."""
    name = 'unet'

    def __init__(self, model, checkpoint, batch_size=512):
        trained, current = checkpoint.get('encoding', {}), encoding_spec()
        if trained != current:
            raise ValueError(f'Checkpoint was trained with encoding {trained}, config has {current}')
        self.model = model.eval()
        self.batch_size = batch_size
        self.device = next(model.parameters()).device

    def _tensor(self, a):
        return torch.as_tensor(np.asarray(a, dtype=np.float32), device=self.device)

    def forward(self, dose, process):
        """Differentiable prediction for tensors on self.device (no batching)."""
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                            enabled=self.device.type == 'cuda'):
            logits = self.model(dose, process)
        return torch.sigmoid(logits[:, 0].float())

    @torch.no_grad()
    def developed(self, dose, process):
        dose, process = np.asarray(dose, dtype=np.float32), np.atleast_2d(process)
        if dose.ndim == 2:
            dose = np.broadcast_to(dose, (len(process),) + dose.shape)
        out = [self.forward(self._tensor(dose[s:s + self.batch_size]), self._tensor(process[s:s + self.batch_size]))
               for s in range(0, len(process), self.batch_size)]
        return torch.cat(out)


class RobustIoUObjective:
    """Mean and std of 1 - soft IoU under process variation."""

    def __init__(self, develop_model, target, offsets):
        self.model = develop_model
        self.target_np = np.asarray(target, dtype=float)
        self.offsets = np.asarray(offsets, dtype=float)        # (K, 7), row 0 = zeros
        self.n_calls = 0

    def evaluate(self, dose, process):
        """dose (n, H, W), process (n, 7) -> mean (n,), std (n,), samples (n, K) as NumPy."""
        dose, process = np.asarray(dose, dtype=float), np.atleast_2d(process)
        n, k = len(process), len(self.offsets)
        perturbed = clip_process(process[:, None, :] + self.offsets[None]).reshape(n * k, -1)
        doses = np.repeat(dose, k, axis=0)
        maps = self.model.developed(doses, perturbed)
        target = torch.as_tensor(self.target_np, device=maps.device)
        f = (1 - soft_iou_against_target(maps, target)).reshape(n, k).cpu().numpy()
        self.n_calls += n
        return f.mean(1), f.std(1), f

    def mu_sigma_torch(self, dose, process):
        """Differentiable mean and std of f for tensors dose (n, H, W), process (n, 7).

        Only available for the U-Net model. Drift offsets are added to the
        continuous dx, dy channels; perturbed values are clamped to the bounds.
        """
        if not isinstance(self.model, UNetDevelopModel):
            raise TypeError('Gradients need the U-Net surrogate')
        dev = self.model.device
        n, k = process.shape[0], len(self.offsets)
        offsets = torch.as_tensor(self.offsets, dtype=torch.float32, device=dev)
        lo = torch.as_tensor(PROCESS_LOW, dtype=torch.float32, device=dev)
        hi = torch.as_tensor(PROCESS_HIGH, dtype=torch.float32, device=dev)
        perturbed = torch.maximum(torch.minimum(process[:, None, :] + offsets[None], hi), lo).reshape(n * k, -1)
        maps = self.model.forward(dose.repeat_interleave(k, dim=0), perturbed)
        target = torch.as_tensor(self.target_np, dtype=torch.float32, device=dev)
        f = (1 - soft_iou_against_target(maps, target)).reshape(n, k)
        return f.mean(1), f.std(1, unbiased=False)
