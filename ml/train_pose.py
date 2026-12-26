"""Train and export the FretSight 8-keypoint real-time Fretboard Pose Detector.

Architecture (`FretboardPoseNet`):
    - Pretrained MobileNetV3-Small backbone (~0.93M feature params)
    - Lightweight multi-scale FPN top-down decoder (strides 32 -> 16 -> 8 -> 4) with CoordConv
    - 8-channel 2D Spatial Soft-Argmax (DSNT) heatmap head for sub-pixel `(x, y)` localization
    - Attention-pooled per-keypoint visibility / confidence head (distinguishing visible `v=2`,
      hand/fretwrap-occluded `v=1`, and out-of-frame `v=0` keypoints for RANSAC homography)
    - Total size: ~1.1M parameters (~4.4 MB FP32 ONNX), real-time on CPU & GPU.

ONNX I/O Contract:
    - Input  `images`:    float32 `[B, 3, H, W]` RGB in `[0.0, 1.0]` (letterboxed with pad=114/255).
                          ImageNet mean/std normalization is fused inside the ONNX graph.
    - Output `keypoints`: float32 `[B, 8, 3]` -> `[x_norm, y_norm, confidence]` per keypoint
                          in `[0.0, 1.0]` relative to `(W, H)`.

Usage:
    # Fast CPU training + ONNX export + validation benchmark:
    .venv/bin/python ml/train_pose.py --samples 600 --val-samples 100 --epochs 22 --out models/fretboard_pose.onnx

    # Full GPU training (10k synthetic samples):
    python ml/train_pose.py --device cuda --samples 10000 --val-samples 1000 --epochs 80 --batch-size 64

    # Export YOLO-pose dataset config for Ultralytics yolo11n-pose cloud GPU training:
    python ml/train_pose.py --format yolo --samples 10000 --dataset-dir datasets/fretsight_yolo_10k
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
from pathlib import Path
import sys
import time
from typing import Any
import warnings

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.models as tv_models

cv2.setNumThreads(1)

from ml.synth_data.generate import write_dataset_yaml
from ml.synth_data.generator import IMG_H, IMG_W, FretboardSynthGenerator
from ml.synth_data.geometry import load_guitar_profile

NUM_KEYPOINTS = 8
DEFAULT_IN_W = 320
DEFAULT_IN_H = 192
LETTERBOX_PAD_VALUE = 114


def letterbox_image(
    img_rgb: np.ndarray,
    dst_w: int = DEFAULT_IN_W,
    dst_h: int = DEFAULT_IN_H,
    pad_val: int = LETTERBOX_PAD_VALUE,
) -> tuple[np.ndarray, float, int, int]:
    """Aspect-ratio-preserving letterbox resize matching `fretsight-vision` Rust preprocessing."""
    src_h, src_w = img_rgb.shape[:2]
    scale = min(dst_w / float(src_w), dst_h / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    pad_x = (dst_w - new_w) // 2
    pad_y = (dst_h - new_h) // 2

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=interp)

    canvas = np.full((dst_h, dst_w, 3), pad_val, dtype=np.uint8)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def unletterbox_keypoints(
    kps_norm: np.ndarray,
    src_w: int,
    src_h: int,
    dst_w: int = DEFAULT_IN_W,
    dst_h: int = DEFAULT_IN_H,
) -> np.ndarray:
    """Convert `[..., 8, 3]` normalized `[x_norm, y_norm, conf]` back to source image pixel coords."""
    scale = min(dst_w / float(src_w), dst_h / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    pad_x = (dst_w - new_w) // 2
    pad_y = (dst_h - new_h) // 2

    out = kps_norm.astype(np.float64).copy()
    out[..., 0] = (out[..., 0] * dst_w - pad_x) / scale
    out[..., 1] = (out[..., 1] * dst_h - pad_y) / scale
    return out


class DSConvBlock(nn.Module):
    """Fast depthwise-separable 3x3 convolution block with BatchNorm + SiLU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FretboardPoseNet(nn.Module):
    """Lightweight real-time 8-keypoint fretboard pose + visibility detector (~1.1M params)."""

    def __init__(
        self,
        in_w: int = DEFAULT_IN_W,
        in_h: int = DEFAULT_IN_H,
        fpn_dim: int = 64,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.in_w = in_w
        self.in_h = in_h
        self.hm_w = in_w // 4
        self.hm_h = in_h // 4
        self.fpn_dim = fpn_dim

        weights = tv_models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = tv_models.mobilenet_v3_small(weights=weights)
        feats = backbone.features

        # MobileNetV3-Small multi-scale stages:
        # s1: stride 4  (16 ch),  s2: stride 8  (24 ch),
        # s3: stride 16 (48 ch),  s4: stride 32 (576 ch)
        self.stage1 = nn.Sequential(*[feats[i] for i in range(0, 2)])
        self.stage2 = nn.Sequential(*[feats[i] for i in range(2, 4)])
        self.stage3 = nn.Sequential(*[feats[i] for i in range(4, 9)])
        self.stage4 = nn.Sequential(*[feats[i] for i in range(9, 13)])

        # Lateral 1x1 projections into shared FPN dimension.
        self.lat4 = nn.Sequential(
            nn.Conv2d(576 + 2, fpn_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
        )
        self.lat3 = nn.Sequential(
            nn.Conv2d(48, fpn_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
        )
        self.lat2 = nn.Sequential(
            nn.Conv2d(24, fpn_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
        )
        self.lat1 = nn.Sequential(
            nn.Conv2d(16, fpn_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(fpn_dim),
            nn.SiLU(inplace=True),
        )

        self.fuse3 = DSConvBlock(fpn_dim, fpn_dim)
        self.fuse2 = DSConvBlock(fpn_dim, fpn_dim)
        self.fuse1 = DSConvBlock(fpn_dim, fpn_dim)

        # Stride-4 DSNT heatmap head with CoordConv channels.
        self.hm_head = nn.Sequential(
            DSConvBlock(fpn_dim + 2, fpn_dim),
            DSConvBlock(fpn_dim, fpn_dim),
            nn.Conv2d(fpn_dim, NUM_KEYPOINTS, kernel_size=1),
        )

        # Per-keypoint visibility / confidence head from attention-pooled local + global features.
        self.kp_embed = nn.Parameter(torch.randn(1, NUM_KEYPOINTS, 16) * 0.05)
        self.vis_head = nn.Sequential(
            nn.Linear(fpn_dim * 2 + 16, 48),
            nn.SiLU(inplace=True),
            nn.Linear(48, 1),
        )

        # ImageNet normalization constants baked into ONNX graph.
        self.register_buffer(
            "img_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "img_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
        )

        # Precomputed normalized coordinate grids for CoordConv and DSNT soft-argmax.
        gx_hm = (torch.arange(self.hm_w, dtype=torch.float32) + 0.5) / float(self.hm_w)
        gy_hm = (torch.arange(self.hm_h, dtype=torch.float32) + 0.5) / float(self.hm_h)
        yy_hm, xx_hm = torch.meshgrid(gy_hm, gx_hm, indexing="ij")
        self.register_buffer("grid_x", xx_hm.contiguous().clone().view(1, 1, self.hm_h, self.hm_w))
        self.register_buffer("grid_y", yy_hm.contiguous().clone().view(1, 1, self.hm_h, self.hm_w))
        coord_p1 = torch.stack([xx_hm * 2.0 - 1.0, yy_hm * 2.0 - 1.0], dim=0).unsqueeze(0).contiguous().clone()
        self.register_buffer("coord_p1", coord_p1)

        s4_h, s4_w = in_h // 32, in_w // 32
        gx_4 = (torch.arange(s4_w, dtype=torch.float32) + 0.5) / float(s4_w)
        gy_4 = (torch.arange(s4_h, dtype=torch.float32) + 0.5) / float(s4_h)
        yy_4, xx_4 = torch.meshgrid(gy_4, gx_4, indexing="ij")
        coord_p4 = torch.stack([xx_4 * 2.0 - 1.0, yy_4 * 2.0 - 1.0], dim=0).unsqueeze(0).contiguous().clone()
        self.register_buffer("coord_p4", coord_p4)

    def forward_features(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run backbone + FPN + DSNT head, returning `(coords, vis_logits, hm_logits, probs)`."""
        x = (images - self.img_mean) / self.img_std

        c1 = self.stage1(x)
        c2 = self.stage2(c1)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)

        bsz = x.shape[0]
        coord4 = self.coord_p4.expand(bsz, -1, -1, -1)
        p4 = self.lat4(torch.cat([c4, coord4], dim=1))

        p3 = self.fuse3(
            self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        )
        p2 = self.fuse2(
            self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        )
        p1 = self.fuse1(
            self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        )

        coord1 = self.coord_p1.expand(bsz, -1, -1, -1)
        hm_logits = self.hm_head(torch.cat([p1, coord1], dim=1))  # (B, 8, H/4, W/4)

        flat_logits = hm_logits.reshape(bsz, NUM_KEYPOINTS, -1)
        probs_flat = F.softmax(flat_logits, dim=-1)
        probs = probs_flat.reshape(bsz, NUM_KEYPOINTS, self.hm_h, self.hm_w)

        x_norm = (probs * self.grid_x).sum(dim=(-2, -1))
        y_norm = (probs * self.grid_y).sum(dim=(-2, -1))
        coords = torch.stack([x_norm, y_norm], dim=-1)  # (B, 8, 2)

        # Attention-pooled local appearance feature at each predicted keypoint via ONNX-friendly bmm.
        p1_flat_t = p1.reshape(bsz, self.fpn_dim, -1).transpose(1, 2)  # (B, HW, C)
        local_feat = torch.bmm(probs_flat, p1_flat_t)  # (B, 8, C)
        global_feat = p4.mean(dim=(-2, -1)).unsqueeze(1).expand(bsz, NUM_KEYPOINTS, -1)
        kp_emb = self.kp_embed.expand(bsz, -1, -1)
        vis_in = torch.cat([local_feat, global_feat, kp_emb], dim=-1)
        vis_logits = self.vis_head(vis_in).squeeze(-1)  # (B, 8)

        return coords, vis_logits, hm_logits, probs

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """ONNX inference forward returning `[B, 8, 3]` -> `[x_norm, y_norm, confidence]`."""
        coords, vis_logits, _, _ = self.forward_features(images)
        conf = torch.sigmoid(vis_logits).unsqueeze(-1)
        return torch.cat([coords, conf], dim=-1)


def _generate_one_cached(args: tuple[int, int, int, str | None]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Worker generating one letterboxed synthetic training sample directly into memory."""
    seed, in_w, in_h, profile_path = args
    profile = load_guitar_profile(profile_path)
    gen = FretboardSynthGenerator(profile=profile)
    sample = gen.generate_sample(seed=seed)

    img_rgb = cv2.cvtColor(sample.image_bgr, cv2.COLOR_BGR2RGB)
    lb_rgb, scale, pad_x, pad_y = letterbox_image(img_rgb, dst_w=in_w, dst_h=in_h)

    kps_norm = np.zeros((NUM_KEYPOINTS, 2), dtype=np.float32)
    for i in range(NUM_KEYPOINTS):
        if sample.visibility[i] > 0:
            x_in = (sample.keypoints_px[i, 0] * scale + pad_x) / float(in_w)
            y_in = (sample.keypoints_px[i, 1] * scale + pad_y) / float(in_h)
            kps_norm[i, 0] = float(np.clip(x_in, 0.0, 1.0))
            kps_norm[i, 1] = float(np.clip(y_in, 0.0, 1.0))

    vis = sample.visibility.astype(np.int64)
    return lb_rgb, kps_norm, vis


def build_synthetic_arrays(
    num_samples: int,
    seed_start: int,
    in_w: int,
    in_h: int,
    workers: int,
    profile_path: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate `num_samples` letterboxed synthetic images + labels in parallel (spawn-safe)."""
    tasks = [(seed_start + i * 31, in_w, in_h, profile_path) for i in range(num_samples)]
    if workers > 1 and num_samples > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            results = list(pool.map(_generate_one_cached, tasks))
    else:
        results = [_generate_one_cached(t) for t in tasks]

    images = np.stack([r[0] for r in results], axis=0)
    kps = np.stack([r[1] for r in results], axis=0)
    vis = np.stack([r[2] for r in results], axis=0)
    return images, kps, vis


def load_yolo_dataset_arrays(
    dataset_dir: Path,
    split: str,
    in_w: int,
    in_h: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load an existing YOLO-pose dataset split (`images/<split>`, `labels/<split>`) into RAM."""
    img_dir = dataset_dir / "images" / split
    lbl_dir = dataset_dir / "labels" / split
    img_paths = sorted(
        p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    )
    if not img_paths:
        raise FileNotFoundError(f"No images found in {img_dir}")

    images_list, kps_list, vis_list = [], [], []
    for img_path in img_paths:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        src_h, src_w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lb_rgb, scale, pad_x, pad_y = letterbox_image(rgb, dst_w=in_w, dst_h=in_h)

        tokens = lbl_path.read_text(encoding="utf-8").strip().split()
        if len(tokens) < 5 + 3 * NUM_KEYPOINTS:
            continue
        kps = np.zeros((NUM_KEYPOINTS, 2), dtype=np.float32)
        vis = np.zeros((NUM_KEYPOINTS,), dtype=np.int64)
        for i in range(NUM_KEYPOINTS):
            xn = float(tokens[5 + 3 * i])
            yn = float(tokens[5 + 3 * i + 1])
            v = int(float(tokens[5 + 3 * i + 2]))
            vis[i] = v
            if v > 0:
                px = xn * src_w
                py = yn * src_h
                kps[i, 0] = float(np.clip((px * scale + pad_x) / float(in_w), 0.0, 1.0))
                kps[i, 1] = float(np.clip((py * scale + pad_y) / float(in_h), 0.0, 1.0))

        images_list.append(lb_rgb)
        kps_list.append(kps)
        vis_list.append(vis)

    return np.stack(images_list, axis=0), np.stack(kps_list, axis=0), np.stack(vis_list, axis=0)


class InMemoryPoseDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Fast in-memory RGB pose dataset with light photometric augmentation."""

    def __init__(
        self,
        images: np.ndarray,
        kps_norm: np.ndarray,
        vis: np.ndarray,
        augment: bool = False,
    ) -> None:
        self.images = images
        self.kps_norm = kps_norm
        self.vis = vis
        self.augment = augment

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_u8 = self.images[idx]
        kps_np = self.kps_norm[idx].copy()
        vis_np = self.vis[idx].copy()
        in_h, in_w = img_u8.shape[:2]

        if self.augment:
            # Exact mild geometric scale + translation jitter (multiplies effective dataset size ~10x).
            if np.random.random() < 0.75:
                s = float(np.random.uniform(0.92, 1.08))
                tx = float(np.random.uniform(-0.05, 0.05) * in_w)
                ty = float(np.random.uniform(-0.05, 0.05) * in_h)
                cx = in_w * 0.5
                cy = in_h * 0.5
                M = np.array(
                    [[s, 0.0, cx * (1.0 - s) + tx], [0.0, s, cy * (1.0 - s) + ty]],
                    dtype=np.float32,
                )
                img_u8 = cv2.warpAffine(
                    img_u8,
                    M,
                    (in_w, in_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(LETTERBOX_PAD_VALUE, LETTERBOX_PAD_VALUE, LETTERBOX_PAD_VALUE),
                )
                for k in range(NUM_KEYPOINTS):
                    if vis_np[k] > 0:
                        px = kps_np[k, 0] * in_w
                        py = kps_np[k, 1] * in_h
                        nx = (M[0, 0] * px + M[0, 2]) / float(in_w)
                        ny = (M[1, 1] * py + M[1, 2]) / float(in_h)
                        if 0.0 <= nx < 1.0 and 0.0 <= ny < 1.0:
                            kps_np[k, 0] = nx
                            kps_np[k, 1] = ny
                        else:
                            kps_np[k, 0] = 0.0
                            kps_np[k, 1] = 0.0
                            vis_np[k] = 0

        img = img_u8.astype(np.float32) / 255.0
        if self.augment:
            # Lightweight tensor-level photometric jitter.
            gain = float(np.random.uniform(0.86, 1.14))
            bias = float(np.random.uniform(-0.04, 0.04))
            ch_gain = np.random.uniform(0.94, 1.06, size=(1, 1, 3)).astype(np.float32)
            img = np.clip(img * gain * ch_gain + bias, 0.0, 1.0)
            if np.random.random() < 0.25:
                noise = np.random.normal(0.0, 0.015, size=img.shape).astype(np.float32)
                img = np.clip(img + noise, 0.0, 1.0)

        tensor = torch.from_numpy(img).permute(2, 0, 1).contiguous()
        kps = torch.from_numpy(kps_np)
        vis = torch.from_numpy(vis_np)
        return tensor, kps, vis


def compute_pose_loss(
    coords: torch.Tensor,
    vis_logits: torch.Tensor,
    hm_logits: torch.Tensor,
    gt_kps: torch.Tensor,
    gt_vis: torch.Tensor,
    in_w: int,
    in_h: int,
    hm_sigma: float = 1.8,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined DSNT sub-pixel Smooth-L1 loss + Gaussian heatmap CE loss + visibility BCE loss."""
    bsz, n_kp, hm_h, hm_w = hm_logits.shape
    device = coords.device

    # Keypoint coordinate weights: v=2 (visible) -> 1.0, v=1 (occluded) -> 0.55, v=0 (oob) -> 0.0.
    kp_weight = torch.where(
        gt_vis == 2,
        torch.ones_like(gt_vis, dtype=torch.float32),
        torch.where(gt_vis == 1, torch.full_like(gt_vis, 0.55, dtype=torch.float32), torch.zeros_like(gt_vis, dtype=torch.float32)),
    )
    weight_sum = kp_weight.sum().clamp_min(1.0)

    # 1. Isotropic pixel-space Smooth-L1 loss in input tensor pixel units (320 x 192).
    scale_xy = torch.tensor([float(in_w), float(in_h)], device=device, dtype=torch.float32).view(1, 1, 2)
    diff_px = (coords - gt_kps) * scale_xy
    coord_err = F.smooth_l1_loss(diff_px, torch.zeros_like(diff_px), beta=0.5, reduction="none").sum(dim=-1)
    loss_coord = (coord_err * kp_weight).sum() / weight_sum

    # 2. Gaussian target heatmap cross-entropy (dense spatial supervision for fast convergence).
    gx = (torch.arange(hm_w, device=device, dtype=torch.float32) + 0.5).view(1, 1, 1, hm_w)
    gy = (torch.arange(hm_h, device=device, dtype=torch.float32) + 0.5).view(1, 1, hm_h, 1)
    cx = (gt_kps[..., 0] * float(hm_w)).view(bsz, n_kp, 1, 1)
    cy = (gt_kps[..., 1] * float(hm_h)).view(bsz, n_kp, 1, 1)

    dist2 = (gx - cx) ** 2 + (gy - cy) ** 2
    target_hm = torch.exp(-0.5 * dist2 / (hm_sigma * hm_sigma))
    target_hm = target_hm / target_hm.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-8)

    log_probs = F.log_softmax(hm_logits.reshape(bsz, n_kp, -1), dim=-1)
    target_flat = target_hm.reshape(bsz, n_kp, -1)
    ce_per_kp = -(target_flat * log_probs).sum(dim=-1)
    loss_hm = (ce_per_kp * kp_weight).sum() / weight_sum

    # 3. Calibrated visibility BCE: v=2 -> 1.0, v=1 -> 0.35, v=0 -> 0.0.
    vis_target = torch.where(
        gt_vis == 2,
        torch.ones_like(gt_vis, dtype=torch.float32),
        torch.where(gt_vis == 1, torch.full_like(gt_vis, 0.35, dtype=torch.float32), torch.zeros_like(gt_vis, dtype=torch.float32)),
    )
    loss_vis = F.binary_cross_entropy_with_logits(vis_logits, vis_target)

    total = loss_coord + 0.65 * loss_hm + 1.5 * loss_vis
    return total, {
        "total": float(total.item()),
        "coord": float(loss_coord.item()),
        "hm": float(loss_hm.item()),
        "vis": float(loss_vis.item()),
    }


@torch.no_grad()
def evaluate_model(
    model: FretboardPoseNet,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    device: torch.device,
    in_w: int,
    in_h: int,
) -> dict[str, float]:
    """Compute mean L2 pixel error at 720p (1280x720) on visible, occluded, and all in-frame keypoints."""
    model.eval()
    errs_all: list[float] = []
    errs_vis: list[float] = []
    errs_occ: list[float] = []
    vis_correct = 0
    vis_total = 0

    for imgs, gt_kps, gt_vis in loader:
        imgs = imgs.to(device)
        preds = model(imgs).cpu().numpy()
        gt_kps_np = gt_kps.numpy()
        gt_vis_np = gt_vis.numpy()

        pred_720 = unletterbox_keypoints(preds, IMG_W, IMG_H, dst_w=in_w, dst_h=in_h)
        gt_dummy = np.concatenate([gt_kps_np, np.ones((*gt_kps_np.shape[:2], 1), dtype=np.float32)], axis=-1)
        gt_720 = unletterbox_keypoints(gt_dummy, IMG_W, IMG_H, dst_w=in_w, dst_h=in_h)

        for b in range(preds.shape[0]):
            for k in range(NUM_KEYPOINTS):
                v = int(gt_vis_np[b, k])
                conf = float(preds[b, k, 2])
                # In-frame visibility classification accuracy at threshold 0.25 (matching RANSAC).
                pred_in = conf >= 0.25
                gt_in = v > 0
                vis_correct += int(pred_in == gt_in)
                vis_total += 1

                if v > 0:
                    err = float(np.linalg.norm(pred_720[b, k, :2] - gt_720[b, k, :2]))
                    errs_all.append(err)
                    if v == 2:
                        errs_vis.append(err)
                    else:
                        errs_occ.append(err)

    return {
        "mean_err_720p_all_px": float(np.mean(errs_all)) if errs_all else 0.0,
        "median_err_720p_all_px": float(np.median(errs_all)) if errs_all else 0.0,
        "mean_err_720p_vis_px": float(np.mean(errs_vis)) if errs_vis else 0.0,
        "median_err_720p_vis_px": float(np.median(errs_vis)) if errs_vis else 0.0,
        "mean_err_720p_occ_px": float(np.mean(errs_occ)) if errs_occ else 0.0,
        "in_frame_acc": float(vis_correct / max(1, vis_total)),
    }


def export_onnx_model(
    model: FretboardPoseNet,
    out_path: Path,
    in_w: int = DEFAULT_IN_W,
    in_h: int = DEFAULT_IN_H,
) -> Path:
    """Export trained `FretboardPoseNet` to a single self-contained ONNX file (`models/fretboard_pose.onnx`)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = model.to("cpu").eval()
    dummy = torch.randn(1, 3, in_h, in_w, dtype=torch.float32)

    # Use legacy TorchScript exporter (dynamo=False) when available for maximum ONNX Runtime
    # compatibility and guaranteed single-file embedded weights without external `.data` sidecars.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            torch.onnx.export(
                model_cpu,
                dummy,
                str(out_path),
                export_params=True,
                opset_version=17,
                do_constant_folding=True,
                input_names=["images"],
                output_names=["keypoints"],
                dynamic_axes={"images": {0: "batch"}, "keypoints": {0: "batch"}},
                dynamo=False,
            )
        except TypeError:
            torch.onnx.export(
                model_cpu,
                dummy,
                str(out_path),
                export_params=True,
                opset_version=17,
                do_constant_folding=True,
                input_names=["images"],
                output_names=["keypoints"],
                dynamic_axes={"images": {0: "batch"}, "keypoints": {0: "batch"}},
            )

    # Verify ONNX graph validity.
    import onnx

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)
    return out_path


def benchmark_onnx_runtime(
    onnx_path: Path,
    val_imgs: np.ndarray,
    val_kps: np.ndarray,
    val_vis: np.ndarray,
    in_w: int = DEFAULT_IN_W,
    in_h: int = DEFAULT_IN_H,
    bench_runs: int = 80,
) -> dict[str, Any]:
    """Validate ONNX Runtime numerical accuracy and measure single-frame CPU latency & FPS."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    # Accuracy over held-out validation set.
    errs_all: list[float] = []
    errs_vis: list[float] = []
    for i in range(len(val_imgs)):
        inp = (val_imgs[i].astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        pred = sess.run(["keypoints"], {"images": inp})[0][0]  # (8, 3)

        pred_720 = unletterbox_keypoints(pred, IMG_W, IMG_H, dst_w=in_w, dst_h=in_h)
        gt_dummy = np.concatenate([val_kps[i], np.ones((NUM_KEYPOINTS, 1), dtype=np.float32)], axis=-1)
        gt_720 = unletterbox_keypoints(gt_dummy, IMG_W, IMG_H, dst_w=in_w, dst_h=in_h)

        for k in range(NUM_KEYPOINTS):
            v = int(val_vis[i, k])
            if v > 0:
                err = float(np.linalg.norm(pred_720[k, :2] - gt_720[k, :2]))
                errs_all.append(err)
                if v == 2:
                    errs_vis.append(err)

    # Latency benchmark (warmup + timed runs).
    sample_inp = (val_imgs[0].astype(np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
    for _ in range(10):
        sess.run(["keypoints"], {"images": sample_inp})

    t0 = time.perf_counter()
    for _ in range(bench_runs):
        sess.run(["keypoints"], {"images": sample_inp})
    elapsed = time.perf_counter() - t0
    avg_ms = (elapsed / bench_runs) * 1000.0
    fps = 1000.0 / max(avg_ms, 1e-6)

    size_mb = onnx_path.stat().st_size / (1024.0 * 1024.0)
    return {
        "onnx_path": str(onnx_path),
        "onnx_size_mb": round(size_mb, 3),
        "ort_mean_err_720p_all_px": round(float(np.mean(errs_all)), 3) if errs_all else 0.0,
        "ort_median_err_720p_all_px": round(float(np.median(errs_all)), 3) if errs_all else 0.0,
        "ort_mean_err_720p_vis_px": round(float(np.mean(errs_vis)), 3) if errs_vis else 0.0,
        "ort_median_err_720p_vis_px": round(float(np.median(errs_vis)), 3) if errs_vis else 0.0,
        "ort_cpu_latency_ms": round(avg_ms, 3),
        "ort_cpu_fps": round(fps, 1),
    }


def export_yolo_pose_config(args: argparse.Namespace) -> None:
    """Generate a YOLO-pose dataset & `dataset.yaml` ready for Ultralytics `yolo11n-pose` training."""
    out_dir = args.dataset_dir or Path("datasets/fretsight_yolo_pose")
    from ml.synth_data.generate import _worker_generate

    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    profile_str = str(args.profile) if args.profile else None
    tasks = []
    for i in range(args.samples):
        tasks.append(
            (
                i,
                args.seed + i * 31,
                str(out_dir / "images" / "train"),
                str(out_dir / "labels" / "train"),
                "train",
                profile_str,
            )
        )
    for i in range(args.val_samples):
        tasks.append(
            (
                i,
                args.seed + 100_000 + i * 37,
                str(out_dir / "images" / "val"),
                str(out_dir / "labels" / "val"),
                "val",
                profile_str,
            )
        )

    if args.workers > 1 and len(tasks) > 1:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            list(pool.map(_worker_generate, tasks))
    else:
        for t in tasks:
            _worker_generate(t)

    yaml_path = write_dataset_yaml(out_dir)
    print(f"[yolo] Wrote YOLO-pose dataset ({args.samples} train / {args.val_samples} val) to {out_dir}")
    print(f"[yolo] Config: {yaml_path}")
    print(
        "[yolo] Recommended cloud GPU training command:\n"
        f"  yolo pose train model=yolo11n-pose.pt data={yaml_path} imgsz=640 epochs={args.epochs} batch=32\n"
        "  yolo export model=runs/pose/train/weights/best.pt format=onnx imgsz=640 simplify=True"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train & export FretSight 8-keypoint Fretboard Pose Detector to ONNX."
    )
    parser.add_argument("--format", choices=["onnx", "yolo"], default="onnx", help="Training/export mode")
    parser.add_argument("--device", default="auto", help="Training device: auto, cpu, or cuda")
    parser.add_argument("--samples", type=int, default=600, help="Number of training samples")
    parser.add_argument("--val-samples", type=int, default=100, help="Number of validation samples")
    parser.add_argument("--epochs", type=int, default=22, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=3.0e-3, help="Peak learning rate for AdamW")
    parser.add_argument("--fpn-dim", type=int, default=48, help="FPN channel width (48 or 64)")
    parser.add_argument("--img-w", type=int, default=DEFAULT_IN_W, help="Network input width")
    parser.add_argument("--img-h", type=int, default=DEFAULT_IN_H, help="Network input height")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    parser.add_argument("--workers", type=int, default=4, help="Parallel synthetic data worker processes")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet backbone weights")
    parser.add_argument("--profile", type=Path, default=None, help="Path to guitar_profile.toml")
    parser.add_argument("--cache-npz", type=Path, default=None, help="Optional NPZ cache path for synthetic samples")
    parser.add_argument("--resume", type=Path, default=None, help="Optional PyTorch checkpoint .pt to initialize/resume from")
    parser.add_argument("--save-ckpt", type=Path, default=None, help="Optional PyTorch checkpoint .pt path to save best weights")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional existing YOLO-pose dataset dir to train on (or output dir for --format yolo)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("models/fretboard_pose.onnx"),
        help="Output ONNX file path",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=Path("models/fretboard_pose_metrics.json"),
        help="Optional JSON metrics report output path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.format == "yolo":
        export_yolo_pose_config(args)
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cpu":
        torch.set_num_threads(min(4, max(1, args.workers)))

    t_start = time.perf_counter()
    profile_str = str(args.profile) if args.profile else None

    if args.dataset_dir is not None and (args.dataset_dir / "images" / "train").exists():
        print(f"[pose] Loading existing YOLO-pose dataset from {args.dataset_dir}...")
        train_imgs, train_kps, train_vis = load_yolo_dataset_arrays(
            args.dataset_dir, "train", args.img_w, args.img_h
        )
        val_imgs, val_kps, val_vis = load_yolo_dataset_arrays(
            args.dataset_dir, "val", args.img_w, args.img_h
        )
    elif args.cache_npz is not None and args.cache_npz.exists():
        print(f"[pose] Loading cached synthetic arrays from {args.cache_npz}...")
        npz = np.load(args.cache_npz)
        train_imgs, train_kps, train_vis = npz["train_imgs"], npz["train_kps"], npz["train_vis"]
        val_imgs, val_kps, val_vis = npz["val_imgs"], npz["val_kps"], npz["val_vis"]
    else:
        print(
            f"[pose] Generating {args.samples} train + {args.val_samples} val synthetic images "
            f"(letterboxed to {args.img_w}x{args.img_h}, workers={args.workers})..."
        )
        t_gen = time.perf_counter()
        train_imgs, train_kps, train_vis = build_synthetic_arrays(
            args.samples, args.seed, args.img_w, args.img_h, args.workers, profile_str
        )
        val_imgs, val_kps, val_vis = build_synthetic_arrays(
            args.val_samples, args.seed + 500_000, args.img_w, args.img_h, args.workers, profile_str
        )
        print(f"[pose] Generated {len(train_imgs) + len(val_imgs)} samples in {time.perf_counter() - t_gen:.1f}s")
        if args.cache_npz is not None:
            args.cache_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                args.cache_npz,
                train_imgs=train_imgs,
                train_kps=train_kps,
                train_vis=train_vis,
                val_imgs=val_imgs,
                val_kps=val_kps,
                val_vis=val_vis,
            )

    train_ds = InMemoryPoseDataset(train_imgs, train_kps, train_vis, augment=True)
    val_ds = InMemoryPoseDataset(val_imgs, val_kps, val_vis, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = FretboardPoseNet(
        in_w=args.img_w,
        in_h=args.img_h,
        fpn_dim=args.fpn_dim,
        pretrained=(not args.no_pretrained) and (args.resume is None),
    ).to(device)
    if args.resume is not None and args.resume.exists():
        print(f"[pose] Resuming weights from {args.resume}...")
        model.load_state_dict(torch.load(args.resume, map_location=device, weights_only=True))

    total_params = sum(p.numel() for p in model.parameters())
    print(
        f"[pose] FretboardPoseNet on {device}: {total_params:,} params "
        f"({total_params / 1e6:.2f}M), input={args.img_w}x{args.img_h}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warmup_epochs = min(2, max(1, args.epochs // 8))

    def lr_lambda(ep: int) -> float:
        if ep < warmup_epochs and args.resume is None:
            return float(ep + 1) / float(warmup_epochs)
        progress = float(ep) / float(max(1, args.epochs))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_vis_err = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_val_metrics: dict[str, float] = {}

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for imgs, gt_kps, gt_vis in train_loader:
            imgs = imgs.to(device)
            gt_kps = gt_kps.to(device)
            gt_vis = gt_vis.to(device)

            optimizer.zero_grad(set_to_none=True)
            coords, vis_logits, hm_logits, _ = model.forward_features(imgs)
            loss, _ = compute_pose_loss(
                coords, vis_logits, hm_logits, gt_kps, gt_vis, args.img_w, args.img_h
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        val_metrics = evaluate_model(model, val_loader, device, args.img_w, args.img_h)
        ep_sec = time.perf_counter() - t_ep
        lr_now = optimizer.param_groups[0]["lr"]

        if val_metrics["mean_err_720p_vis_px"] < best_vis_err:
            best_vis_err = val_metrics["mean_err_720p_vis_px"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_metrics = val_metrics
            if args.save_ckpt is not None:
                args.save_ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save(best_state, args.save_ckpt)

        print(
            f"[pose] Epoch {epoch:02d}/{args.epochs:02d} ({ep_sec:.1f}s, lr={lr_now:.5f}) | "
            f"loss={running_loss / max(1, n_batches):.3f} | "
            f"val_vis={val_metrics['mean_err_720p_vis_px']:.2f}px "
            f"(med={val_metrics['median_err_720p_vis_px']:.2f}px) | "
            f"val_all={val_metrics['mean_err_720p_all_px']:.2f}px | "
            f"in_frame_acc={val_metrics['in_frame_acc'] * 100:.1f}%"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    onnx_path = export_onnx_model(model, args.out, in_w=args.img_w, in_h=args.img_h)
    ort_bench = benchmark_onnx_runtime(
        onnx_path, val_imgs, val_kps, val_vis, in_w=args.img_w, in_h=args.img_h
    )

    report = {
        "architecture": "FretboardPoseNet (MobileNetV3-Small + FPN + CoordConv + DSNT)",
        "params": total_params,
        "input_hw": [args.img_h, args.img_w],
        "train_samples": int(len(train_imgs)),
        "val_samples": int(len(val_imgs)),
        "epochs": args.epochs,
        "device": str(device),
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "best_val_metrics": {k: round(v, 4) for k, v in best_val_metrics.items()},
        "onnx_runtime_benchmark": ort_bench,
    }
    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n=== Fretboard Pose ONNX Export & Validation Report ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
