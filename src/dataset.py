"""
OccupancyDataset
================
Dataset loader for nuScenes-style driving sequences.
Loads T consecutive camera frames + BEV occupancy ground-truth labels.

Directory structure expected:
    data/
      train/
        scene_0001/
          frame_0000.jpg
          frame_0001.jpg
          ...
          occupancy_0000.npy   ← BEV label (H, W) with class IDs
        scene_0002/
          ...
      val/
        ...

Classes:
    0 = free space
    1 = vehicle
    2 = pedestrian
    3 = cyclist
    4 = unknown

For quick prototyping without nuScenes, use SyntheticOccupancyDataset below.
"""

import os
import glob
import numpy as np
from pathlib import Path
from typing import Optional, Callable

import torch
from torch.utils.data import Dataset
from PIL import Image


# ─────────────────────────────────────────────────────────────────────────────
# Real Dataset (nuScenes-compatible structure)
# ─────────────────────────────────────────────────────────────────────────────

class OccupancyDataset(Dataset):
    """
    Loads sequences of camera frames + occupancy labels.
    """
    CLASS_NAMES = ["free", "vehicle", "pedestrian", "cyclist", "unknown"]

    def __init__(
        self,
        root: str,
        split: str = "train",
        seq_len: int = 4,
        transform: Optional[Callable] = None,
        img_size: tuple = (384, 640),
    ):
        self.root = Path(root) / split
        self.seq_len = seq_len
        self.transform = transform
        self.img_size = img_size

        # Collect all scenes
        self.scenes = sorted([d for d in self.root.iterdir() if d.is_dir()])
        self.samples = self._build_sample_list()

        print(f"[{split}] {len(self.scenes)} scenes → {len(self.samples)} samples")

    def _build_sample_list(self):
        samples = []
        for scene_dir in self.scenes:
            frames = sorted(scene_dir.glob("frame_*.jpg"))
            labels = sorted(scene_dir.glob("occupancy_*.npy"))

            if len(frames) < self.seq_len or len(labels) < self.seq_len:
                continue

            # Sliding window: each sample is T consecutive frames
            for i in range(len(frames) - self.seq_len + 1):
                samples.append({
                    "frames": frames[i: i + self.seq_len],
                    "label":  labels[i + self.seq_len - 1],  # label at last frame
                })
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load T frames
        frame_tensors = []
        for fpath in sample["frames"]:
            img = Image.open(fpath).convert("RGB")
            if self.transform:
                img = self.transform(img)
            else:
                img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
            frame_tensors.append(img)

        frames = torch.stack(frame_tensors, dim=0)  # (T, 3, H, W)

        # Load BEV occupancy label
        label = np.load(sample["label"]).astype(np.int64)
        label = torch.from_numpy(label)  # (bev_H, bev_W)

        return {"frames": frames, "occupancy": label}


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic Dataset (for testing without nuScenes)
# ─────────────────────────────────────────────────────────────────────────────

class SyntheticOccupancyDataset(Dataset):
    """
    Generates synthetic random data for unit testing and CI pipelines.
    Produces realistic tensor shapes without requiring real data.
    """
    def __init__(
        self,
        num_samples: int = 200,
        seq_len: int = 4,
        img_h: int = 384,
        img_w: int = 640,
        bev_h: int = 256,
        bev_w: int = 256,
        num_classes: int = 5,
    ):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.img_h = img_h
        self.img_w = img_w
        self.bev_h = bev_h
        self.bev_w = bev_w
        self.num_classes = num_classes

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Synthetic frames: mostly 0 (free space), sparse objects
        frames = torch.randn(self.seq_len, 3, self.img_h, self.img_w)

        # Synthetic occupancy: class 0 dominates, sparse objects placed randomly
        label = torch.zeros(self.bev_h, self.bev_w, dtype=torch.long)
        num_objects = np.random.randint(1, 8)
        for _ in range(num_objects):
            h = np.random.randint(0, self.bev_h - 5)
            w = np.random.randint(0, self.bev_w - 5)
            cls = np.random.randint(1, self.num_classes)
            sh = np.random.randint(3, 8)
            sw = np.random.randint(3, 8)
            label[h:h+sh, w:w+sw] = cls

        return {"frames": frames, "occupancy": label}


# ─────────────────────────────────────────────────────────────────────────────
# Quick test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ds = SyntheticOccupancyDataset(num_samples=10, seq_len=4)
    sample = ds[0]
    print(f"Frames shape:    {sample['frames'].shape}")     # (4, 3, 384, 640)
    print(f"Occupancy shape: {sample['occupancy'].shape}")  # (256, 256)
    print(f"Unique classes:  {sample['occupancy'].unique()}")
