"""Train the U-Net surrogate: (RGB dose map + process channels) -> soft developed map.

Steps
  1. Generate (or load cached) train / val / test / unseen splits (dataset.py).
  2. Train with AdamW + one-cycle learning-rate schedule, BCE loss on the
     soft labels (optionally + Dice), bfloat16 autocast on GPU.
  3. Keep the checkpoint with the lowest validation loss (BCE covers developing
     and non-developing samples alike; soft IoU ignores the latter).
  4. Test it on the test split and the unseen bowtie split (unet/evaluate.py).

Usage:
    python -m unet.train --epochs 40 --batch-size 64      # from the code/ folder
"""
import argparse
import json
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from unet import plotting
from dataset.config import DEFAULT_SPLIT_SIZES, RANDOM_SEED
from unet.config import UNET_RESULTS_DIR, CHECKPOINT_DIR, DEFAULT_CHECKPOINT, UNET_IN_CHANNELS, UNET_OUT_CHANNELS
from dataset.synthetic import LithoDataset, load_or_generate
from bo.design_space import PROCESS_SPECS
from unet.encoding import encoding_spec
from unet.evaluate import evaluate, run_evaluation, summarise
from twinlitho.batch import default_device
from unet.metrics import BCEDiceLoss
from unet.model import DoseProcessUNet


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    # With soft (0-1) labels, BCE alone is minimised exactly at the true map.
    # A Dice term pushes predictions towards 0/1 and biases the soft edges.
    p.add_argument('--dice-weight', type=float, default=0.0)
    p.add_argument('--n-train', type=int, default=DEFAULT_SPLIT_SIZES['train'])
    p.add_argument('--n-val', type=int, default=DEFAULT_SPLIT_SIZES['val'])
    p.add_argument('--regenerate', action='store_true', help='re-simulate cached datasets')
    p.add_argument('--checkpoint', default=str(DEFAULT_CHECKPOINT))
    p.add_argument('--seed', type=int, default=RANDOM_SEED)
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model, loader, optimizer, scheduler, loss_fn, device):
    """One pass over the training data; returns the mean loss."""
    model.train()
    total = 0.0
    for dose, process, labels, _ in loader:
        dose, process = dose.to(device, non_blocking=True), process.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        # bfloat16 has float32's range, so no GradScaler is needed.
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits = model(dose, process)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total += loss.item() * len(dose)
    return total / len(loader.dataset)


def save_checkpoint(path, model, epoch, val_metrics, args):
    torch.save({
        'model_state': model.state_dict(),
        'in_channels': UNET_IN_CHANNELS,
        'num_classes': UNET_OUT_CHANNELS,
        'epoch': epoch,
        'val_metrics': {k: v for k, v in val_metrics.items() if np.isscalar(v)},
        # The encoding must match at inference time (surrogate.py checks this).
        'encoding': encoding_spec(),
        'process_specs': [s.__dict__ for s in PROCESS_SPECS],
        'train_args': vars(args),
    }, path)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = default_device()
    print(f'Device: {device}')

    # ---- data -------------------------------------------------------------
    train_data = load_or_generate('train', args.n_train, args.regenerate)
    val_data = load_or_generate('val', args.n_val, args.regenerate)
    train_loader = DataLoader(LithoDataset(train_data), batch_size=args.batch_size,
                              shuffle=True, drop_last=True, pin_memory=device.type == 'cuda')
    val_loader = DataLoader(LithoDataset(val_data), batch_size=2 * args.batch_size, shuffle=False)
    print(f'Train {len(train_loader.dataset)} | val {len(val_loader.dataset)} samples; '
          f'mean developed fraction {train_data["soft"].mean():.3f}')

    # ---- model, optimiser, loss --------------------------------------------
    model = DoseProcessUNet(UNET_IN_CHANNELS, UNET_OUT_CHANNELS).to(device)
    print(f'U-Net parameters: {sum(p.numel() for p in model.parameters()):,}')
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * len(train_loader), pct_start=0.1)
    loss_fn = BCEDiceLoss(dice_weight=args.dice_weight)

    # ---- training loop -------------------------------------------------------
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    history = {'train_loss': [], 'val_loss': [], 'val_soft_iou': [], 'val_hard_iou': [], 'val_mae': []}
    best_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, loss_fn, device)
        val = evaluate(model, val_loader, device, loss_fn)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val['loss'])
        history['val_soft_iou'].append(val['soft_iou'])
        history['val_hard_iou'].append(val['hard_iou'])
        history['val_mae'].append(val['mae'])
        improved = val['loss'] < best_loss
        if improved:
            best_loss = val['loss']
            save_checkpoint(args.checkpoint, model, epoch, val, args)
        print(f'Epoch {epoch:3d}/{args.epochs} | train loss {train_loss:.4f} | '
              f'val loss {val["loss"]:.4f} | {summarise("val", val)} | '
              f'{time.perf_counter() - t0:.1f} s{"  *saved*" if improved else ""}')

    out_dir = UNET_RESULTS_DIR / 'unet_training'
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'history.json').write_text(json.dumps(history, indent=2))
    plotting.plot_training_curves(history, out_dir / 'training_curves.png')
    print(f'Best validation loss {best_loss:.4f}; checkpoint {args.checkpoint}')

    # ---- test on held-out layouts and the unseen family -----------------------
    run_evaluation(args.checkpoint)


if __name__ == '__main__':
    main()
