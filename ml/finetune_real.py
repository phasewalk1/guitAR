"""Mixed-batch real-clip fine-tuning for FretSight `FretboardPoseNet`.

Combines:
  - **80% synthetic Epiphone LP Jr renders** (`ml/synth_data`) to preserve broad camera pose,
    occlusion, and nut fretwrap generalization without catastrophic forgetting, AND
  - **20% real labeled keyframes** (from `ml/label_keyframes.py` `keyframes_labels.npz` / `.json`),
    heavily augmented with brightness/contrast shifts, color jitter, random perspective & affine
    homography warps (exact keypoint reprojection!), Gaussian/motion blur, and sensor noise.

Workflow:
  1. Loads pretrained `FretboardPoseNet` checkpoint (via `--ckpt`, e.g., `scratch/pose_best.pt`)
     or initializes a fresh model (`--no-pretrained` supported for fast offline tests).
  2. Evaluates BEFORE fine-tuning on both held-out real validation keyframes and synthetic val split.
  3. Runs mixed-batch AdamW training with linear warmup + cosine LR decay (`CosineAnnealingLR`).
  4. Evaluates AFTER fine-tuning, prints a crisp before-vs-after 720p pixel-error comparison table,
     saves updated checkpoint + JSON report, and automatically re-exports `models/fretboard_pose.onnx`!

Usage:
    .venv/bin/python ml/finetune_real.py \
        --real-labels fixtures/labeled_real/keyframes_labels.npz \
        --ckpt scratch/pose_best.pt \
        --synth-samples 400 \
        --epochs 15 \
        --out models/fretboard_pose.onnx
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ml.synth_data.generator import IMG_H, IMG_W
from ml.train_pose import (
    DEFAULT_IN_H,
    DEFAULT_IN_W,
    LETTERBOX_PAD_VALUE,
    NUM_KEYPOINTS,
    FretboardPoseNet,
    InMemoryPoseDataset,
    benchmark_onnx_runtime,
    build_synthetic_arrays,
    compute_pose_loss,
    evaluate_model,
    export_onnx_model,
    letterbox_image,
)


def load_real_labels(
    path: Path,
    in_w: int = DEFAULT_IN_W,
    in_h: int = DEFAULT_IN_H,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load real labeled keyframes from either `keyframes_labels.npz` or `keyframes_labels.json`."""
    if path.is_dir():
        npz_cand = path / "keyframes_labels.npz"
        json_cand = path / "keyframes_labels.json"
        if npz_cand.exists():
            path = npz_cand
        elif json_cand.exists():
            path = json_cand
        else:
            raise FileNotFoundError(f"No keyframes_labels.npz or .json found in {path}")

    if path.suffix.lower() == ".npz":
        npz = np.load(path)
        imgs = npz["images"]
        kps = npz["kps_norm"].astype(np.float32)
        vis = npz["vis"].astype(np.int64)
        return imgs, kps, vis

    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        base_dir = path.parent
        imgs_list, kps_list, vis_list = [], [], []
        for entry in data["frames"]:
            img_path = base_dir / entry["image"]
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                raise FileNotFoundError(f"Keyframe image missing: {img_path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            lb, scale, pad_x, pad_y = letterbox_image(rgb, dst_w=in_w, dst_h=in_h)
            kps_px = np.asarray(entry["keypoints_px"], dtype=np.float64)
            vis_arr = np.asarray(entry["visibility"], dtype=np.int64)
            kps_norm = np.zeros((NUM_KEYPOINTS, 2), dtype=np.float32)
            for k in range(NUM_KEYPOINTS):
                if vis_arr[k] > 0:
                    xn = (kps_px[k, 0] * scale + pad_x) / float(in_w)
                    yn = (kps_px[k, 1] * scale + pad_y) / float(in_h)
                    kps_norm[k, 0] = float(np.clip(xn, 0.0, 1.0))
                    kps_norm[k, 1] = float(np.clip(yn, 0.0, 1.0))
            imgs_list.append(lb)
            kps_list.append(kps_norm)
            vis_list.append(vis_arr)
        return (
            np.stack(imgs_list, axis=0),
            np.stack(kps_list, axis=0),
            np.stack(vis_list, axis=0),
        )

    raise ValueError(f"Unsupported real labels format: {path}")


def augment_real_sample(
    img_u8: np.ndarray,
    kps_norm: np.ndarray,
    vis: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strong geometric + photometric augmentation for small real-clip keyframe sets.

    Applies random perspective homography jitter (with exact keypoint transformation!),
    brightness/contrast/gamma/channel shifts, Gaussian or directional motion blur, and sensor noise.
    """
    in_h, in_w = img_u8.shape[:2]
    img = img_u8.copy()
    kps = kps_norm.copy()
    vis_out = vis.copy()

    # 1. Random perspective + scale/rotation/translation warp (exact projective transform on keypoints!).
    if rng.random() < 0.85:
        src_pts = np.array(
            [[0.0, 0.0], [in_w - 1.0, 0.0], [in_w - 1.0, in_h - 1.0], [0.0, in_h - 1.0]],
            dtype=np.float32,
        )
        # Subtle corner perturbation + global scale/shift/rotation.
        cx, cy = in_w * 0.5, in_h * 0.5
        angle = math.radians(float(rng.uniform(-10.0, 10.0)))
        scale = float(rng.uniform(0.88, 1.12))
        tx = float(rng.uniform(-0.07, 0.07) * in_w)
        ty = float(rng.uniform(-0.07, 0.07) * in_h)
        ca, sa = math.cos(angle) * scale, math.sin(angle) * scale

        dst_pts = np.zeros_like(src_pts)
        for i in range(4):
            dx = src_pts[i, 0] - cx
            dy = src_pts[i, 1] - cy
            jx = float(rng.uniform(-0.035, 0.035) * in_w)
            jy = float(rng.uniform(-0.035, 0.035) * in_h)
            dst_pts[i, 0] = cx + ca * dx - sa * dy + tx + jx
            dst_pts[i, 1] = cy + sa * dx + ca * dy + ty + jy

        H = cv2.getPerspectiveTransform(src_pts, dst_pts)
        img = cv2.warpPerspective(
            img,
            H,
            (in_w, in_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(LETTERBOX_PAD_VALUE, LETTERBOX_PAD_VALUE, LETTERBOX_PAD_VALUE),
        )

        for k in range(NUM_KEYPOINTS):
            if vis_out[k] > 0:
                p = np.array([kps[k, 0] * in_w, kps[k, 1] * in_h, 1.0], dtype=np.float64)
                q = H @ p
                if abs(q[2]) < 1e-8:
                    vis_out[k] = 0
                    kps[k] = 0.0
                    continue
                nx = float(q[0] / q[2]) / float(in_w)
                ny = float(q[1] / q[2]) / float(in_h)
                if 0.0 <= nx < 1.0 and 0.0 <= ny < 1.0:
                    kps[k, 0] = nx
                    kps[k, 1] = ny
                else:
                    kps[k] = 0.0
                    vis_out[k] = 0

    # 2. Random Gaussian blur or directional motion blur (webcam shutter blur).
    blur_roll = rng.random()
    if blur_roll < 0.25:
        ksize = int(rng.choice([3, 5]))
        img = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=float(rng.uniform(0.4, 1.4)))
    elif blur_roll < 0.42:
        klen = int(rng.choice([3, 5, 7]))
        kernel = np.zeros((klen, klen), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[klen // 2, :] = 1.0 / klen
        else:
            np.fill_diagonal(kernel, 1.0 / klen)
        img = cv2.filter2D(img, -1, kernel)

    # 3. Strong brightness / contrast / gamma / white-balance jitter + sensor noise.
    img_f = img.astype(np.float32) / 255.0
    contrast = float(rng.uniform(0.72, 1.30))
    brightness = float(rng.uniform(-0.10, 0.10))
    gamma = float(rng.uniform(0.80, 1.25))
    ch_gain = rng.uniform(0.88, 1.12, size=(1, 1, 3)).astype(np.float32)

    img_f = np.clip((img_f - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)
    img_f = np.power(np.clip(img_f, 1e-4, 1.0), gamma)
    img_f = np.clip(img_f * ch_gain, 0.0, 1.0)

    if rng.random() < 0.45:
        sigma = float(rng.uniform(0.008, 0.03))
        noise = rng.normal(0.0, sigma, size=img_f.shape).astype(np.float32)
        img_f = np.clip(img_f + noise, 0.0, 1.0)

    return img_f, kps, vis_out


class StrongRealPoseDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Dataset wrapper over real labeled keyframes with strong perspective/blur/photometric augmentation."""

    def __init__(
        self,
        images: np.ndarray,
        kps_norm: np.ndarray,
        vis: np.ndarray,
        augment: bool = True,
        seed: int = 2026,
    ) -> None:
        self.images = images
        self.kps_norm = kps_norm
        self.vis = vis
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return int(self.images.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        img_u8 = self.images[idx]
        kps_np = self.kps_norm[idx].copy()
        vis_np = self.vis[idx].copy()
        if self.augment:
            img_f, kps_np, vis_np = augment_real_sample(img_u8, kps_np, vis_np, self.rng)
        else:
            img_f = img_u8.astype(np.float32) / 255.0

        tensor = torch.from_numpy(img_f).permute(2, 0, 1).contiguous()
        return tensor, torch.from_numpy(kps_np), torch.from_numpy(vis_np)


def sample_mixed_batch(
    synth_ds: InMemoryPoseDataset,
    real_ds: StrongRealPoseDataset,
    batch_size: int,
    real_fraction: float,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble one mixed mini-batch with `(1 - real_fraction)` synthetic + `real_fraction` real samples."""
    n_real = max(1, int(round(batch_size * real_fraction)))
    n_real = min(n_real, batch_size - 1) if batch_size > 1 else 1
    n_synth = batch_size - n_real

    imgs, kps, vis = [], [], []
    if n_synth > 0:
        s_idx = rng.integers(0, len(synth_ds), size=n_synth)
        for idx in s_idx:
            im, kp, vi = synth_ds[int(idx)]
            imgs.append(im)
            kps.append(kp)
            vis.append(vi)

    r_idx = rng.integers(0, len(real_ds), size=n_real)
    for idx in r_idx:
        im, kp, vi = real_ds[int(idx)]
        imgs.append(im)
        kps.append(kp)
        vis.append(vi)

    return torch.stack(imgs, dim=0), torch.stack(kps, dim=0), torch.stack(vis, dim=0)


def split_real_train_val(
    images: np.ndarray,
    kps: np.ndarray,
    vis: np.ndarray,
    val_fraction: float = 0.2,
    seed: int = 2026,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Deterministically split real labeled keyframes into train and held-out validation splits."""
    n = int(images.shape[0])
    if n < 2:
        return (images, kps, vis), (images, kps, vis)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = max(1, min(n - 1, int(round(n * val_fraction))))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    return (
        (images[train_idx], kps[train_idx], vis[train_idx]),
        (images[val_idx], kps[val_idx], vis[val_idx]),
    )


def finetune_pose_model(
    real_labels_path: Path,
    out_onnx: Path,
    *,
    ckpt_path: Path | None = None,
    save_ckpt: Path | None = None,
    metrics_out: Path | None = None,
    synth_samples: int = 320,
    synth_val_samples: int = 40,
    real_fraction: float = 0.20,
    real_val_fraction: float = 0.25,
    epochs: int = 12,
    steps_per_epoch: int | None = None,
    batch_size: int = 16,
    lr: float = 6e-4,
    fpn_dim: int = 48,
    in_w: int = DEFAULT_IN_W,
    in_h: int = DEFAULT_IN_H,
    device_str: str = "auto",
    workers: int = 2,
    seed: int = 2026,
    pretrained_backbone: bool = True,
    profile_path: Path | None = None,
    cache_npz: Path | None = None,
) -> dict[str, Any]:
    """Run mixed-batch (80% synth / 20% real) fine-tuning, compare before/after val error, and export ONNX."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    if device.type == "cpu":
        torch.set_num_threads(min(4, max(1, workers)))

    t_start = time.perf_counter()

    # 1. Load & split real keyframes.
    real_imgs, real_kps, real_vis = load_real_labels(real_labels_path, in_w=in_w, in_h=in_h)
    (r_tr_im, r_tr_kp, r_tr_vi), (r_va_im, r_va_kp, r_va_vi) = split_real_train_val(
        real_imgs, real_kps, real_vis, val_fraction=real_val_fraction, seed=seed
    )

    # 2. Load or generate synthetic pool.
    profile_str = str(profile_path) if profile_path else None
    if cache_npz is not None and cache_npz.exists():
        npz = np.load(cache_npz)
        s_tr_im = npz["train_imgs"][:synth_samples]
        s_tr_kp = npz["train_kps"][:synth_samples]
        s_tr_vi = npz["train_vis"][:synth_samples]
        s_va_im = npz["val_imgs"][:synth_val_samples]
        s_va_kp = npz["val_kps"][:synth_val_samples]
        s_va_vi = npz["val_vis"][:synth_val_samples]
    else:
        s_tr_im, s_tr_kp, s_tr_vi = build_synthetic_arrays(
            synth_samples, seed + 17, in_w, in_h, workers, profile_str
        )
        s_va_im, s_va_kp, s_va_vi = build_synthetic_arrays(
            synth_val_samples, seed + 600_000, in_w, in_h, workers, profile_str
        )

    synth_train_ds = InMemoryPoseDataset(s_tr_im, s_tr_kp, s_tr_vi, augment=True)
    real_train_ds = StrongRealPoseDataset(r_tr_im, r_tr_kp, r_tr_vi, augment=True, seed=seed)
    real_val_loader = DataLoader(
        InMemoryPoseDataset(r_va_im, r_va_kp, r_va_vi, augment=False),
        batch_size=max(1, min(batch_size, len(r_va_im))),
        shuffle=False,
    )
    synth_val_loader = DataLoader(
        InMemoryPoseDataset(s_va_im, s_va_kp, s_va_vi, augment=False),
        batch_size=max(1, min(batch_size, len(s_va_im))),
        shuffle=False,
    )

    # 3. Build model & optionally load pretrained FretboardPoseNet checkpoint.
    load_imgnet = pretrained_backbone and (ckpt_path is None or not ckpt_path.exists())
    model = FretboardPoseNet(in_w=in_w, in_h=in_h, fpn_dim=fpn_dim, pretrained=load_imgnet).to(device)
    loaded_ckpt = False
    if ckpt_path is not None and ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        loaded_ckpt = True

    # 4. Evaluate BEFORE fine-tuning.
    before_real = evaluate_model(model, real_val_loader, device, in_w, in_h)
    before_synth = evaluate_model(model, synth_val_loader, device, in_w, in_h)

    # 5. Mixed-batch fine-tuning with cosine LR decay.
    steps = steps_per_epoch or max(4, int(math.ceil(len(synth_train_ds) / max(1, batch_size))))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = max(1, epochs * steps)
    warmup_steps = max(1, total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for _ in range(steps):
            imgs, gt_kps, gt_vis = sample_mixed_batch(
                synth_train_ds, real_train_ds, batch_size, real_fraction, rng
            )
            imgs = imgs.to(device)
            gt_kps = gt_kps.to(device)
            gt_vis = gt_vis.to(device)

            optimizer.zero_grad(set_to_none=True)
            coords, vis_logits, hm_logits, _ = model.forward_features(imgs)
            loss, _ = compute_pose_loss(coords, vis_logits, hm_logits, gt_kps, gt_vis, in_w, in_h)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item())

        val_real = evaluate_model(model, real_val_loader, device, in_w, in_h)
        val_synth = evaluate_model(model, synth_val_loader, device, in_w, in_h)
        # Prioritize real-domain accuracy (70%) while guarding synthetic generalization (30%).
        score = 0.70 * val_real["mean_err_720p_all_px"] + 0.30 * val_synth["mean_err_720p_all_px"]
        if score < best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(loss_sum / steps, 4),
                "real_val_err_px": round(val_real["mean_err_720p_all_px"], 3),
                "synth_val_err_px": round(val_synth["mean_err_720p_all_px"], 3),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        print(
            f"[finetune] ep {epoch:02d}/{epochs} | loss={loss_sum / steps:.3f} | "
            f"real_val={val_real['mean_err_720p_all_px']:.2f}px | "
            f"synth_val={val_synth['mean_err_720p_all_px']:.2f}px | "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

    model.load_state_dict(best_state)
    after_real = evaluate_model(model, real_val_loader, device, in_w, in_h)
    after_synth = evaluate_model(model, synth_val_loader, device, in_w, in_h)

    if save_ckpt is not None:
        save_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, save_ckpt)

    export_onnx_model(model, out_onnx, in_w=in_w, in_h=in_h)
    ort_bench = benchmark_onnx_runtime(
        out_onnx, r_va_im, r_va_kp, r_va_vi, in_w=in_w, in_h=in_h, bench_runs=20
    )

    elapsed_sec = time.perf_counter() - t_start
    delta_real_px = after_real["mean_err_720p_all_px"] - before_real["mean_err_720p_all_px"]

    report: dict[str, Any] = {
        "real_labels": str(real_labels_path),
        "loaded_checkpoint": str(ckpt_path) if loaded_ckpt else None,
        "real_train_count": int(len(r_tr_im)),
        "real_val_count": int(len(r_va_im)),
        "synth_train_count": int(len(s_tr_im)),
        "real_batch_fraction": real_fraction,
        "synth_batch_fraction": round(1.0 - real_fraction, 3),
        "epochs": epochs,
        "elapsed_sec": round(elapsed_sec, 2),
        "before_real_val": {k: round(v, 3) for k, v in before_real.items()},
        "after_real_val": {k: round(v, 3) for k, v in after_real.items()},
        "delta_real_val_px": round(delta_real_px, 3),
        "before_synth_val": {k: round(v, 3) for k, v in before_synth.items()},
        "after_synth_val": {k: round(v, 3) for k, v in after_synth.items()},
        "onnx_export": ort_bench,
        "history": history,
    }

    print(
        "\n=== Fine-Tuning Validation Summary (720p Mean L2 Pixel Error) ===\n"
        f"  Real Held-Out Val : {before_real['mean_err_720p_all_px']:.2f} px -> "
        f"{after_real['mean_err_720p_all_px']:.2f} px ({delta_real_px:+.2f} px)\n"
        f"  Synth Held-Out Val: {before_synth['mean_err_720p_all_px']:.2f} px -> "
        f"{after_synth['mean_err_720p_all_px']:.2f} px\n"
        f"  Exported ONNX     : {out_onnx} ({ort_bench['onnx_size_mb']} MB, {ort_bench['ort_cpu_latency_ms']} ms CPU)"
    )

    if metrics_out is not None:
        metrics_out.parent.mkdir(parents=True, exist_ok=True)
        metrics_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mixed-batch (80% synthetic / 20% real) fine-tuning + ONNX re-export for FretboardPoseNet."
    )
    parser.add_argument(
        "--real-labels",
        type=Path,
        required=True,
        help="Path to keyframes_labels.npz, keyframes_labels.json, or directory containing them",
    )
    parser.add_argument("--ckpt", type=Path, default=Path("scratch/pose_best.pt"), help="Pretrained .pt checkpoint")
    parser.add_argument("--save-ckpt", type=Path, default=Path("scratch/pose_finetuned.pt"), help="Output .pt checkpoint")
    parser.add_argument("--out", type=Path, default=Path("models/fretboard_pose.onnx"), help="Re-exported ONNX path")
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=Path("models/finetune_real_metrics.json"),
        help="Before/after validation JSON summary path",
    )
    parser.add_argument("--synth-samples", type=int, default=320, help="Synthetic training pool size")
    parser.add_argument("--synth-val-samples", type=int, default=40, help="Synthetic validation pool size")
    parser.add_argument("--real-fraction", type=float, default=0.20, help="Real-keyframe fraction per mixed batch (default 0.20)")
    parser.add_argument("--real-val-fraction", type=float, default=0.25, help="Held-out fraction of real keyframes")
    parser.add_argument("--epochs", type=int, default=15, help="Fine-tuning epochs")
    parser.add_argument("--steps-per-epoch", type=int, default=None, help="Optional fixed steps per epoch")
    parser.add_argument("--batch-size", type=int, default=16, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=6e-4, help="Peak cosine LR for fine-tuning")
    parser.add_argument("--fpn-dim", type=int, default=48, help="FPN channel width matching checkpoint (48 or 64)")
    parser.add_argument("--device", default="auto", help="Training device: auto, cpu, or cuda")
    parser.add_argument("--workers", type=int, default=2, help="Synthetic generation workers")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet download if starting from scratch")
    parser.add_argument("--profile", type=Path, default=None, help="Optional guitar_profile.toml path")
    parser.add_argument("--cache-npz", type=Path, default=None, help="Optional cached synthetic NPZ")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    finetune_pose_model(
        real_labels_path=args.real_labels,
        out_onnx=args.out,
        ckpt_path=args.ckpt,
        save_ckpt=args.save_ckpt,
        metrics_out=args.metrics_out,
        synth_samples=args.synth_samples,
        synth_val_samples=args.synth_val_samples,
        real_fraction=args.real_fraction,
        real_val_fraction=args.real_val_fraction,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        batch_size=args.batch_size,
        lr=args.lr,
        fpn_dim=args.fpn_dim,
        device_str=args.device,
        workers=args.workers,
        seed=args.seed,
        pretrained_backbone=not args.no_pretrained,
        profile_path=args.profile,
        cache_npz=args.cache_npz,
    )


if __name__ == "__main__":
    main()
