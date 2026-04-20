"""
Training Script — OccupancyNet
================================
Trains the occupancy grid prediction model on nuScenes-style data.
Supports mixed precision, gradient clipping, LR scheduling, and MLflow logging.

Usage:
    python train.py --config configs/train_config.yaml
"""

import argparse
import os
import time
from pathlib import Path

import mlflow
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision import transforms

from model import OccupancyNet
from dataset import OccupancyDataset
from losses import OccupancyLoss
from metrics import OccupancyMetrics
import yaml


# ─────────────────────────────────────────────────────────────────────────────
# Configuration loader
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, scaler, device, epoch):
    model.train()
    total_loss = 0.0
    t0 = time.time()

    for step, batch in enumerate(loader):
        frames = batch["frames"].to(device, non_blocking=True)     # (B, T, 3, H, W)
        gt_occ = batch["occupancy"].to(device, non_blocking=True)  # (B, bev_H, bev_W)

        optimizer.zero_grad(set_to_none=True)

        with autocast():
            out = model(frames)
            loss = criterion(out["logits"], gt_occ)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

        if step % 50 == 0:
            elapsed = time.time() - t0
            print(f"  Epoch {epoch} | Step {step}/{len(loader)} "
                  f"| Loss: {loss.item():.4f} | {elapsed:.1f}s elapsed")

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion, metrics, device):
    model.eval()
    total_loss = 0.0
    metrics.reset()

    for batch in loader:
        frames = batch["frames"].to(device, non_blocking=True)
        gt_occ = batch["occupancy"].to(device, non_blocking=True)

        with autocast():
            out = model(frames)
            loss = criterion(out["logits"], gt_occ)

        total_loss += loss.item()
        preds = out["occupancy"].argmax(dim=1)  # (B, H, W)
        metrics.update(preds, gt_occ)

    results = metrics.compute()
    results["val_loss"] = total_loss / len(loader)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Main training entry
# ─────────────────────────────────────────────────────────────────────────────

def main(cfg: dict):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    # ── Data
    img_transform = transforms.Compose([
        transforms.Resize((cfg["img_h"], cfg["img_w"])),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_ds = OccupancyDataset(
        root=cfg["data_root"], split="train",
        seq_len=cfg["seq_len"], transform=img_transform
    )
    val_ds = OccupancyDataset(
        root=cfg["data_root"], split="val",
        seq_len=cfg["seq_len"], transform=img_transform
    )

    train_loader = DataLoader(
        train_ds, batch_size=cfg["batch_size"], shuffle=True,
        num_workers=cfg["num_workers"], pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["batch_size"], shuffle=False,
        num_workers=cfg["num_workers"], pin_memory=True
    )

    # ── Model
    model = OccupancyNet(
        seq_len=cfg["seq_len"],
        img_h=cfg["img_h"],
        img_w=cfg["img_w"],
        bev_h=cfg["bev_h"],
        bev_w=cfg["bev_w"],
        feat_channels=cfg["feat_channels"],
        pretrained_backbone=cfg["pretrained"],
    ).to(device)

    print(f"Model parameters: {model.num_params:,}")

    # ── Optimizer + Scheduler
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg["lr"],
        steps_per_epoch=len(train_loader),
        epochs=cfg["epochs"], pct_start=0.1,
    )
    scaler = GradScaler()

    # ── Loss + Metrics
    criterion = OccupancyLoss(
        num_classes=5,
        class_weights=torch.tensor(cfg.get("class_weights",
                                            [0.2, 2.0, 3.0, 3.0, 1.0])).to(device)
    )
    metrics = OccupancyMetrics(num_classes=5, device=device)

    # ── MLflow logging
    mlflow.set_experiment("OccupancyNet-Tesla")
    with mlflow.start_run(run_name=cfg.get("run_name", "default")):
        mlflow.log_params({k: v for k, v in cfg.items()
                           if isinstance(v, (int, float, str, bool))})

        best_miou = 0.0
        ckpt_dir = Path(cfg["checkpoint_dir"])
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, cfg["epochs"] + 1):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch}/{cfg['epochs']}")
            print(f"{'='*60}")

            train_loss = train_one_epoch(
                model, train_loader, optimizer, criterion, scaler, device, epoch
            )
            scheduler.step()

            val_results = evaluate(model, val_loader, criterion, metrics, device)

            print(f"\n  Train Loss: {train_loss:.4f}")
            print(f"  Val Loss:   {val_results['val_loss']:.4f}")
            print(f"  mIoU:       {val_results['miou']:.4f}")
            print(f"  Pixel Acc:  {val_results['pixel_acc']:.4f}")

            # MLflow logging
            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_results["val_loss"],
                "miou": val_results["miou"],
                "pixel_acc": val_results["pixel_acc"],
                "lr": scheduler.get_last_lr()[0],
            }, step=epoch)

            # Save best checkpoint
            if val_results["miou"] > best_miou:
                best_miou = val_results["miou"]
                ckpt_path = ckpt_dir / "best_model.pth"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "miou": best_miou,
                    "config": cfg,
                }, ckpt_path)
                print(f"  ✓ Saved best model (mIoU={best_miou:.4f})")
                mlflow.log_artifact(str(ckpt_path))

        print(f"\nTraining complete. Best mIoU: {best_miou:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    main(cfg)
