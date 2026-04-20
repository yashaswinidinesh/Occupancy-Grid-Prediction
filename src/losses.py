"""
Losses and Metrics for Occupancy Grid Prediction
=================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Loss Function
# ─────────────────────────────────────────────────────────────────────────────

class OccupancyLoss(nn.Module):
    """
    Combined loss for occupancy grid prediction:
      - Weighted Cross-Entropy  (handles class imbalance: free space dominates)
      - Lovász-Softmax          (optimizes IoU directly)

    Alpha blending between the two losses.
    """

    def __init__(
        self,
        num_classes: int = 5,
        class_weights: Optional[torch.Tensor] = None,
        alpha: float = 0.6,   # weight for CE loss
    ):
        super().__init__()
        self.alpha = alpha
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=255)

    def lovasz_softmax(self, probs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Multi-class Lovász-Softmax loss.
        Directly optimizes mean IoU over classes.
        Reference: Berman et al., CVPR 2018.
        """
        B, C, H, W = probs.shape
        loss = 0.0
        num_classes = C

        for c in range(num_classes):
            fg = (labels == c).float()   # foreground mask for class c
            if fg.sum() == 0:
                continue

            errors = (fg - probs[:, c]).abs()
            errors_sorted, perm = torch.sort(errors.view(-1), descending=True)
            fg_sorted = fg.view(-1)[perm]

            # Lovász extension
            inter = fg_sorted.cumsum(0)
            union = inter + (1 - fg_sorted).cumsum(0)
            jaccard = 1.0 - inter / union.clamp(min=1e-6)

            loss += (errors_sorted * jaccard).mean()

        return loss / num_classes

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  (B, C, H, W) — raw model logits
            targets: (B, H, W)    — integer class labels [0..C-1]
        """
        # Resize logits to match target spatial size if needed
        if logits.shape[-2:] != targets.shape[-2:]:
            logits = F.interpolate(logits, size=targets.shape[-2:],
                                   mode="bilinear", align_corners=False)

        ce_loss = self.ce(logits, targets)

        probs = torch.softmax(logits, dim=1)
        lovasz_loss = self.lovasz_softmax(probs, targets)

        total = self.alpha * ce_loss + (1 - self.alpha) * lovasz_loss
        return total


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation Metrics
# ─────────────────────────────────────────────────────────────────────────────

class OccupancyMetrics:
    """
    Computes:
      - Per-class IoU
      - Mean IoU (mIoU)
      - Pixel accuracy
    """
    CLASS_NAMES = ["free", "vehicle", "pedestrian", "cyclist", "unknown"]

    def __init__(self, num_classes: int = 5, device: torch.device = torch.device("cpu")):
        self.num_classes = num_classes
        self.device = device
        self.reset()

    def reset(self):
        self.confusion = torch.zeros(
            self.num_classes, self.num_classes,
            dtype=torch.long, device=self.device
        )

    def update(self, preds: torch.Tensor, labels: torch.Tensor):
        """
        Args:
            preds:  (B, H, W) predicted class IDs
            labels: (B, H, W) ground truth class IDs
        """
        mask = (labels >= 0) & (labels < self.num_classes)
        flat_pred = preds[mask].view(-1)
        flat_lab  = labels[mask].view(-1)

        idx = flat_lab * self.num_classes + flat_pred
        self.confusion += torch.bincount(idx, minlength=self.num_classes**2).view(
            self.num_classes, self.num_classes
        )

    def compute(self) -> dict:
        tp = self.confusion.diagonal()
        fp = self.confusion.sum(0) - tp
        fn = self.confusion.sum(1) - tp

        iou_per_class = tp.float() / (tp + fp + fn).float().clamp(min=1e-6)
        miou = iou_per_class.mean().item()
        pixel_acc = (tp.sum().float() / self.confusion.sum().float()).item()

        result = {
            "miou": miou,
            "pixel_acc": pixel_acc,
        }
        for i, name in enumerate(self.CLASS_NAMES):
            result[f"iou_{name}"] = iou_per_class[i].item()

        return result
