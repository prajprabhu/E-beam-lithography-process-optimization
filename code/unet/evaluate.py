"""Test and validate a trained U-Net on held-out splits.

Compares the predicted soft developed map with the physics soft map:
  * soft IoU  : sum(min) / sum(max) of the two maps, averaged over samples
                whose physics map develops (any pixel >= 0.5). On samples that
                develop nothing, soft IoU compares two near-zero maps and is
                meaningless, so those are scored by
  * empty FP  : fraction of non-developing samples where the U-Net predicts
                any developed pixel (>= 0.5)
  * MAE       : mean absolute error per pixel
  * hard IoU / Dice / pixel accuracy after thresholding both maps at 0.5
for
  * test   : new layouts of the training families (lines, dots, rings)
  * unseen : bowties, a geometry family never seen in training
and saves example predictions and IoU histograms.

Usage:
    python -m unet.evaluate [--checkpoint unet/checkpoints/unet_best.pth]      # from the code/ folder
"""
import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from unet import plotting
from dataset.config import DEFAULT_SPLIT_SIZES
from unet.config import UNET_RESULTS_DIR, DEFAULT_CHECKPOINT
from dataset.synthetic import CONTRAST_COL, LithoDataset, load_or_generate
from twinlitho.batch import default_device
from unet.metrics import iou_dice, soft_iou
from unet.model import load_unet


@torch.no_grad()
def evaluate(model, loader, device, loss_fn=None):
    """Metrics of `model` on `loader`; also returns per-sample soft IoU and predicted maps."""
    model.eval()
    losses, soft, hard, dices, abs_err, correct, pixels, preds = [], [], [], [], 0.0, 0, 0, []
    for dose, process, labels, _ in loader:
        dose, process, labels = dose.to(device), process.to(device), labels.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits = model(dose, process)
        if loss_fn is not None:
            losses.append(loss_fn(logits, labels).item() * len(dose))
        prob = torch.sigmoid(logits.float())
        soft.append(soft_iou(prob, labels).cpu())
        iou, dice = iou_dice(prob >= 0.5, labels >= 0.5)
        hard.append(iou.cpu())
        dices.append(dice.cpu())
        abs_err += (prob - labels).abs().sum().item()
        correct += ((prob >= 0.5) == (labels >= 0.5)).sum().item()
        pixels += labels.numel()
        preds.append(prob[:, 0].cpu())
    soft = torch.cat(soft).numpy()
    hard = torch.cat(hard).numpy()
    preds = torch.cat(preds).numpy()
    labels_np = loader.dataset.labels[:, 0].numpy()
    develops = (labels_np >= 0.5).any(axis=(1, 2))
    false_pos = (preds[~develops] >= 0.5).any(axis=(1, 2))
    out = {
        'soft_iou': float(soft[develops].mean()) if develops.any() else float('nan'),
        'empty_fp_rate': float(false_pos.mean()) if (~develops).any() else 0.0,
        'n_developing': int(develops.sum()),
        'mae': abs_err / pixels,
        'hard_iou': float(hard.mean()),
        'hard_dice': float(torch.cat(dices).mean()),
        'pixel_accuracy': correct / pixels,
        'per_sample_soft_iou': soft,
        'predictions': preds,
    }
    if loss_fn is not None:
        out['loss'] = sum(losses) / len(loader.dataset)
    return out


def summarise(name, m):
    return (f"{name:7s} soft IoU {m['soft_iou']:.4f} | empty FP {100 * m['empty_fp_rate']:.1f}% | "
            f"MAE {m['mae']:.4f} | hard IoU {m['hard_iou']:.4f} | pixel acc {m['pixel_accuracy']:.5f}")


def run_evaluation(checkpoint=DEFAULT_CHECKPOINT, splits=('test', 'unseen'), batch_size=128,
                   n_examples=6, out_dir=UNET_RESULTS_DIR / 'unet_eval', seed=0):
    device = default_device()
    model, _ = load_unet(checkpoint, device)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    report, per_split = {}, {}

    for split in splits:
        data = load_or_generate(split, DEFAULT_SPLIT_SIZES[split])
        loader = DataLoader(LithoDataset(data), batch_size=batch_size, shuffle=False)
        m = evaluate(model, loader, device)
        print(summarise(split, m))
        develops = (data['soft'] >= 0.5).any(axis=(1, 2))
        per_split[split] = m['per_sample_soft_iou'][develops]
        report[split] = {k: v for k, v in m.items() if k not in ('per_sample_soft_iou', 'predictions')}

        # Show the worst developing sample plus random developing ones.
        candidates = np.flatnonzero(develops)
        worst = int(candidates[np.argmin(m['per_sample_soft_iou'][candidates])])
        idx = [worst] + list(rng.choice(candidates, n_examples - 1, replace=False))
        titles = [f"{data['families'][i]} | mean dose {data['dose'][i][data['target'][i] > 0].mean():.2g}, "
                  f"contrast {data['process'][i, CONTRAST_COL]:.3g}" for i in idx]
        plotting.plot_examples(data['dose'][idx], data['soft'][idx], m['predictions'][idx],
                               m['per_sample_soft_iou'][idx], titles, out_dir / f'examples_{split}.png')

    plotting.plot_iou_histograms(per_split, out_dir / 'iou_histograms.png')
    (out_dir / 'metrics.json').write_text(json.dumps(report, indent=2))
    print(f'Saved evaluation figures and metrics to {out_dir}')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', default=str(DEFAULT_CHECKPOINT))
    parser.add_argument('--splits', nargs='+', default=['test', 'unseen'])
    parser.add_argument('--batch-size', type=int, default=128)
    args = parser.parse_args()
    run_evaluation(args.checkpoint, args.splits, args.batch_size)


if __name__ == '__main__':
    main()
