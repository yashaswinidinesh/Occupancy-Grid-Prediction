"""
Occupancy Grid Prediction Network
==================================
Predicts future Bird's Eye View (BEV) occupancy maps from monocular RGB camera frames.
Inspired by Tesla's Occupancy Networks used in FSD v12.

Architecture:
  - EfficientNet-B4 backbone for image feature extraction
  - IPM (Inverse Perspective Mapping) for BEV projection
  - Temporal Transformer for multi-frame fusion
  - Convolutional decoder for occupancy prediction

Author: Yashaswini Dinesh
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights
import math


# ─────────────────────────────────────────────────────────────────────────────
# 1. Image Feature Encoder (EfficientNet-B4 backbone)
# ─────────────────────────────────────────────────────────────────────────────

class ImageEncoder(nn.Module):
    """
    Extracts rich 2D features from a monocular camera image using
    EfficientNet-B4. Returns multi-scale feature maps.
    """
    def __init__(self, pretrained: bool = True, out_channels: int = 256):
        super().__init__()
        weights = EfficientNet_B4_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b4(weights=weights)

        # Use feature layers only (drop classifier head)
        self.features = backbone.features  # returns (B, 1792, H/32, W/32)

        # Project to uniform channel dimension
        self.proj = nn.Sequential(
            nn.Conv2d(1792, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W) normalized RGB image
        Returns:
            features: (B, out_channels, H/32, W/32)
        """
        feats = self.features(x)
        return self.proj(feats)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Inverse Perspective Mapping (IPM) Module
# ─────────────────────────────────────────────────────────────────────────────

class IPMTransform(nn.Module):
    """
    Lifts 2D perspective features into a Bird's Eye View (BEV) grid.
    Uses a learnable homography approximated via deformable sampling.

    Real Tesla approach uses full camera intrinsics + extrinsics; here we
    learn the mapping via a lightweight MLP-predicted offset grid.
    """
    def __init__(self, feat_channels: int, bev_h: int = 64, bev_w: int = 64):
        super().__init__()
        self.bev_h = bev_h
        self.bev_w = bev_w

        # Learn sampling offsets from input features
        self.offset_predictor = nn.Sequential(
            nn.AdaptiveAvgPool2d((bev_h, bev_w)),
            nn.Conv2d(feat_channels, 2, kernel_size=1),  # 2 = (dx, dy)
            nn.Tanh(),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            feats: (B, C, h, w) perspective feature map
        Returns:
            bev_feats: (B, C, bev_h, bev_w)
        """
        B, C, _, _ = feats.shape

        # Build base identity grid in BEV space
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, self.bev_h, device=feats.device),
            torch.linspace(-1, 1, self.bev_w, device=feats.device),
            indexing="ij",
        )
        base_grid = torch.stack([grid_x, grid_y], dim=-1)  # (bev_h, bev_w, 2)
        base_grid = base_grid.unsqueeze(0).expand(B, -1, -1, -1)

        # Predict learned offsets and add to base grid
        offsets = self.offset_predictor(feats)  # (B, 2, bev_h, bev_w)
        offsets = offsets.permute(0, 2, 3, 1) * 0.1  # scale offsets

        sampling_grid = base_grid + offsets  # (B, bev_h, bev_w, 2)

        # Bilinear sample from perspective feature map
        bev_feats = F.grid_sample(
            feats, sampling_grid, mode="bilinear",
            padding_mode="zeros", align_corners=True,
        )
        # Resize to exact BEV dimensions
        bev_feats = F.interpolate(bev_feats, size=(self.bev_h, self.bev_w),
                                   mode="bilinear", align_corners=False)
        return bev_feats


# ─────────────────────────────────────────────────────────────────────────────
# 3. Temporal Transformer (multi-frame fusion)
# ─────────────────────────────────────────────────────────────────────────────

class PositionalEncoding2D(nn.Module):
    """Sinusoidal 2D positional encoding for BEV feature grids."""
    def __init__(self, channels: int, h: int, w: int):
        super().__init__()
        pe = torch.zeros(channels, h, w)
        y_pos = torch.arange(h).unsqueeze(1).float()
        x_pos = torch.arange(w).unsqueeze(0).float()
        div = torch.exp(torch.arange(0, channels // 2, 2).float()
                        * (-math.log(10000.0) / (channels // 2)))
        pe[0::4, :, :] = torch.sin(y_pos * div[: h // 2 + 1]).unsqueeze(2)[:channels // 4]
        pe[1::4, :, :] = torch.cos(y_pos * div[: h // 2 + 1]).unsqueeze(2)[:channels // 4]
        pe[2::4, :, :] = torch.sin(x_pos * div[: w // 2 + 1]).unsqueeze(1)[:channels // 4]
        pe[3::4, :, :] = torch.cos(x_pos * div[: w // 2 + 1]).unsqueeze(1)[:channels // 4]
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class TemporalTransformer(nn.Module):
    """
    Fuses BEV features across T timesteps using multi-head self-attention.
    Captures temporal context for predicting future occupancy.
    """
    def __init__(self, channels: int, num_heads: int = 8,
                 num_layers: int = 3, dropout: float = 0.1):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=channels, nhead=num_heads,
            dim_feedforward=channels * 4, dropout=dropout,
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.temporal_embed = nn.Embedding(16, channels)  # up to 16 timesteps

    def forward(self, bev_seq: torch.Tensor) -> torch.Tensor:
        """
        Args:
            bev_seq: (B, T, C, H, W) sequence of BEV feature maps
        Returns:
            fused: (B, C, H, W) temporally fused BEV features
        """
        B, T, C, H, W = bev_seq.shape

        # Flatten spatial dims → sequence tokens: (B, T*H*W, C)
        tokens = bev_seq.view(B, T, C, H * W).permute(0, 1, 3, 2)  # (B, T, H*W, C)
        tokens = tokens.reshape(B, T * H * W, C)

        # Add temporal positional embeddings
        t_ids = torch.arange(T, device=bev_seq.device).unsqueeze(1).expand(T, H * W).reshape(-1)
        t_embed = self.temporal_embed(t_ids).unsqueeze(0)  # (1, T*H*W, C)
        tokens = tokens + t_embed

        # Transformer encoding
        fused_tokens = self.transformer(tokens)  # (B, T*H*W, C)

        # Take last T timestep tokens → reshape back to BEV
        last_tokens = fused_tokens[:, -H * W:, :]  # (B, H*W, C)
        fused = last_tokens.permute(0, 2, 1).reshape(B, C, H, W)
        return fused


# ─────────────────────────────────────────────────────────────────────────────
# 4. Occupancy Decoder
# ─────────────────────────────────────────────────────────────────────────────

class OccupancyDecoder(nn.Module):
    """
    Decodes fused BEV features into multi-class occupancy grid.
    Predicts per-voxel probability for: free, vehicle, pedestrian, cyclist, unknown.
    """
    NUM_CLASSES = 5  # free | vehicle | pedestrian | cyclist | unknown

    def __init__(self, in_channels: int, bev_h: int = 64, bev_w: int = 64):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Conv2d(in_channels, 256, 3, padding=1),
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),

            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),

            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, self.NUM_CLASSES, 1),  # logits
        )

    def forward(self, bev_feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            bev_feats: (B, C, H, W)
        Returns:
            logits: (B, NUM_CLASSES, H*4, W*4) occupancy logits
        """
        return self.decoder(bev_feats)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Full OccupancyNet Model
# ─────────────────────────────────────────────────────────────────────────────

class OccupancyNet(nn.Module):
    """
    End-to-end Occupancy Grid Prediction Network.

    Input:  Sequence of T monocular RGB frames  (B, T, 3, H, W)
    Output: Future BEV occupancy logits          (B, NUM_CLASSES, bev_H, bev_W)

    Pipeline:
        Frames → ImageEncoder → IPMTransform → TemporalTransformer → OccupancyDecoder
    """

    def __init__(
        self,
        seq_len: int = 4,
        img_h: int = 384,
        img_w: int = 640,
        bev_h: int = 64,
        bev_w: int = 64,
        feat_channels: int = 256,
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.bev_h = bev_h
        self.bev_w = bev_w

        self.encoder = ImageEncoder(pretrained=pretrained_backbone,
                                    out_channels=feat_channels)
        self.ipm = IPMTransform(feat_channels, bev_h=bev_h, bev_w=bev_w)
        self.temporal_fusion = TemporalTransformer(
            channels=feat_channels, num_heads=8, num_layers=3
        )
        self.decoder = OccupancyDecoder(feat_channels, bev_h=bev_h, bev_w=bev_w)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, frames: torch.Tensor) -> dict:
        """
        Args:
            frames: (B, T, 3, H, W) — sequence of RGB frames

        Returns:
            dict with:
                'logits':      (B, NUM_CLASSES, bev_H*4, bev_W*4) raw logits
                'occupancy':   (B, NUM_CLASSES, bev_H*4, bev_W*4) softmax probs
                'bev_features':(B, C, bev_H, bev_W) intermediate BEV features
        """
        B, T, C, H, W = frames.shape
        assert T == self.seq_len, f"Expected {self.seq_len} frames, got {T}"

        # Encode each frame independently
        frames_flat = frames.view(B * T, C, H, W)
        feats_flat = self.encoder(frames_flat)               # (B*T, C, h, w)
        _, Cf, hf, wf = feats_flat.shape

        # Project each frame's features to BEV
        bev_flat = self.ipm(feats_flat)                      # (B*T, C, bev_h, bev_w)
        bev_seq = bev_flat.view(B, T, Cf, self.bev_h, self.bev_w)

        # Fuse across time
        bev_fused = self.temporal_fusion(bev_seq)            # (B, C, bev_h, bev_w)

        # Decode to occupancy
        logits = self.decoder(bev_fused)                     # (B, K, bev_h*4, bev_w*4)
        occupancy = torch.softmax(logits, dim=1)

        return {
            "logits": logits,
            "occupancy": occupancy,
            "bev_features": bev_fused,
        }

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# Quick sanity check
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = OccupancyNet(seq_len=4, img_h=384, img_w=640,
                         bev_h=64, bev_w=64, pretrained_backbone=False)
    print(f"OccupancyNet parameters: {model.num_params:,}")

    dummy = torch.randn(2, 4, 3, 384, 640)  # batch=2, T=4 frames
    out = model(dummy)
    print(f"Logits shape:    {out['logits'].shape}")       # (2, 5, 256, 256)
    print(f"Occupancy shape: {out['occupancy'].shape}")
    print(f"BEV feat shape:  {out['bev_features'].shape}") # (2, 256, 64, 64)
