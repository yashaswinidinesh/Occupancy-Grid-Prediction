"""
Inference + BEV Visualization
==============================
Run OccupancyNet on a sequence of images and render the predicted
Bird's Eye View occupancy grid as a color-coded top-down map.

Usage:
    python inference.py --checkpoint checkpoints/best_model.pth \
                        --frames data/sample/frame_0000.jpg data/sample/frame_0001.jpg \
                                 data/sample/frame_0002.jpg data/sample/frame_0003.jpg \
                        --output output/bev_prediction.png
"""

import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from model import OccupancyNet


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

CLASS_COLORS = {
    0: (200, 200, 200),   # free    — light gray
    1: (220,  50,  50),   # vehicle — red
    2: ( 50, 150, 220),   # pedestrian — blue
    3: ( 50, 200,  80),   # cyclist — green
    4: (180, 130,  50),   # unknown — amber
}
CLASS_NAMES = ["Free", "Vehicle", "Pedestrian", "Cyclist", "Unknown"]

IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_frames(paths: list, img_h: int = 384, img_w: int = 640) -> torch.Tensor:
    transform = transforms.Compose([
        transforms.Resize((img_h, img_w)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMG_MEAN, std=IMG_STD),
    ])
    frames = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        frames.append(transform(img))
    return torch.stack(frames, dim=0).unsqueeze(0)  # (1, T, 3, H, W)


# ─────────────────────────────────────────────────────────────────────────────
# BEV Visualization
# ─────────────────────────────────────────────────────────────────────────────

def occupancy_to_rgb(occ_class: np.ndarray) -> np.ndarray:
    """Convert (H, W) class map to (H, W, 3) RGB image."""
    h, w = occ_class.shape
    rgb = np.ones((h, w, 3), dtype=np.uint8) * 200

    for cls_id, color in CLASS_COLORS.items():
        mask = occ_class == cls_id
        rgb[mask] = color

    return rgb


def render_bev(occ_class: np.ndarray, confidence: np.ndarray,
               frame_imgs: list, save_path: str):
    """
    Renders a comprehensive visualization:
      Left:  Input camera frames (last 2 of sequence)
      Right: Predicted BEV occupancy map with confidence overlay
    """
    fig = plt.figure(figsize=(16, 9), facecolor="#0d0d0d")
    fig.suptitle("OccupancyNet — BEV Prediction (Tesla-style)",
                 color="white", fontsize=14, fontweight="bold", y=0.97)

    # ── Input frames (top left)
    for i, (ax_idx, img) in enumerate(zip([1, 2], frame_imgs[-2:])):
        ax = fig.add_subplot(3, 3, ax_idx)
        ax.imshow(img)
        ax.set_title(f"Frame T-{1-i}", color="white", fontsize=9)
        ax.axis("off")

    # ── BEV occupancy
    ax_bev = fig.add_subplot(1, 2, 2)
    bev_rgb = occupancy_to_rgb(occ_class)
    ax_bev.imshow(bev_rgb, origin="lower")
    ax_bev.set_title("Predicted BEV Occupancy Grid", color="white", fontsize=11)
    ax_bev.set_xlabel("Lateral (px)", color="gray")
    ax_bev.set_ylabel("Longitudinal (px)", color="gray")
    ax_bev.tick_params(colors="gray")
    for spine in ax_bev.spines.values():
        spine.set_edgecolor("#333")

    # Draw ego vehicle position (bottom center)
    h, w = occ_class.shape
    ego_y, ego_x = h // 10, w // 2
    ax_bev.plot(ego_x, ego_y, marker="^", color="yellow",
                markersize=12, label="Ego vehicle")

    # Legend
    patches = [
        mpatches.Patch(color=np.array(c) / 255., label=n)
        for c, n in zip(CLASS_COLORS.values(), CLASS_NAMES)
    ]
    ax_bev.legend(handles=patches, loc="upper right",
                  fontsize=8, facecolor="#1a1a1a", labelcolor="white")

    # ── Confidence heatmap
    ax_conf = fig.add_subplot(3, 3, 3)
    im = ax_conf.imshow(confidence, cmap="hot", vmin=0, vmax=1, origin="lower")
    ax_conf.set_title("Prediction Confidence", color="white", fontsize=9)
    ax_conf.axis("off")
    plt.colorbar(im, ax=ax_conf, fraction=0.046, pad=0.04)

    # ── Class distribution bar
    ax_bar = fig.add_subplot(3, 3, 6)
    class_counts = [(occ_class == c).sum() / occ_class.size
                    for c in range(len(CLASS_NAMES))]
    bars = ax_bar.bar(CLASS_NAMES, class_counts,
                      color=[np.array(c) / 255. for c in CLASS_COLORS.values()])
    ax_bar.set_title("Class Distribution", color="white", fontsize=9)
    ax_bar.set_facecolor("#1a1a1a")
    ax_bar.tick_params(colors="gray", labelsize=7)
    ax_bar.set_ylabel("Fraction", color="gray", fontsize=8)

    for ax in fig.get_axes():
        ax.set_facecolor("#1a1a1a")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
    print(f"Saved visualization → {save_path}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Inference
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(checkpoint: str, frame_paths: list, output: str,
                  device: str = "cpu"):
    device = torch.device(device if torch.cuda.is_available() or device == "cpu"
                          else "cpu")

    # Load checkpoint
    ckpt = torch.load(checkpoint, map_location=device)
    cfg = ckpt["config"]

    model = OccupancyNet(
        seq_len=cfg["seq_len"], img_h=cfg["img_h"], img_w=cfg["img_w"],
        bev_h=cfg["bev_h"], bev_w=cfg["bev_w"],
        feat_channels=cfg["feat_channels"], pretrained_backbone=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint (epoch {ckpt['epoch']}, mIoU={ckpt['miou']:.4f})")

    # Preprocess
    frames_tensor = preprocess_frames(frame_paths,
                                       cfg["img_h"], cfg["img_w"]).to(device)

    # Forward
    out = model(frames_tensor)
    occ_probs = out["occupancy"][0].cpu().numpy()     # (C, H, W)
    occ_class = occ_probs.argmax(axis=0)              # (H, W)
    confidence = occ_probs.max(axis=0)                # (H, W)

    # Load original frames for visualization
    raw_frames = [np.array(Image.open(p).convert("RGB")) for p in frame_paths]

    render_bev(occ_class, confidence, raw_frames, output)

    # Print stats
    print("\nClass distribution:")
    for i, name in enumerate(CLASS_NAMES):
        pct = (occ_class == i).sum() / occ_class.size * 100
        print(f"  {name:12s}: {pct:.1f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--frames", nargs="+", required=True)
    parser.add_argument("--output", default="output/bev.png")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import os
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    run_inference(args.checkpoint, args.frames, args.output, args.device)
