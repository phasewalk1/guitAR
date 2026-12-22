"""CLI entrypoint for generating YOLO-pose synthetic fretboard datasets and visual sanity grids.

Example:
    python -m ml.synth_data.generate --num-samples 200 --out scratch/synth_sample_200 --grid assets/synth_grid.png
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import cv2

from ml.synth_data.generator import FretboardSynthGenerator, render_sanity_grid
from ml.synth_data.geometry import load_guitar_profile


def _worker_generate(args: tuple[int, int, str, str, str, str | None]) -> dict[str, int | bool]:
    idx, seed, img_dir, lbl_dir, split, profile_path = args
    profile = load_guitar_profile(profile_path)
    gen = FretboardSynthGenerator(profile=profile)
    sample = gen.generate_sample(seed=seed)

    stem = f"{split}_{idx:06d}"
    img_path = Path(img_dir) / f"{stem}.jpg"
    lbl_path = Path(lbl_dir) / f"{stem}.txt"

    cv2.imwrite(str(img_path), sample.image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    lbl_path.write_text(sample.yolo_label + "\n", encoding="utf-8")

    return {
        "is_epiphone": sample.style_name == "LP Jr Ebony",
        "has_fretwrap": sample.has_fretwrap,
        "fretwrap_occludes_nut": sample.fretwrap_occludes_nut,
        "has_hand": sample.has_hand,
        "vis_kps": int((sample.visibility == 2).sum()),
        "occ_kps": int((sample.visibility == 1).sum()),
        "oob_kps": int((sample.visibility == 0).sum()),
    }


def write_dataset_yaml(out_dir: Path) -> Path:
    """Write Ultralytics YOLO-pose `dataset.yaml` matching 8 fretboard keypoints."""
    yaml_text = (
        f"path: {out_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "\n"
        "kpt_shape: [8, 3]\n"
        "flip_idx: [1, 0, 3, 2, 5, 4, 7, 6]\n"
        "\n"
        "names:\n"
        "  0: fretboard\n"
    )
    yaml_path = out_dir / "dataset.yaml"
    yaml_path.write_text(yaml_text, encoding="utf-8")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate procedural 720p synthetic fretboard YOLO-pose dataset."
    )
    parser.add_argument("--num-samples", type=int, default=200, help="Total images to generate")
    parser.add_argument(
        "--out", type=Path, default=Path("scratch/synth_sample_200"), help="Output dataset root"
    )
    parser.add_argument("--val-split", type=float, default=0.15, help="Validation split fraction")
    parser.add_argument("--seed", type=int, default=2026, help="Base deterministic random seed")
    parser.add_argument(
        "--workers", type=int, default=4, help="Parallel worker processes (1 for single-threaded)"
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=None,
        help="Optional path to guitar_profile.toml (defaults to configs/guitar_profile.toml)",
    )
    parser.add_argument(
        "--grid",
        type=Path,
        default=None,
        help="Optional output path for 4x3 annotated sanity-check grid PNG (e.g. assets/synth_grid.png)",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    out_dir: Path = args.out
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    num_val = max(1, int(round(args.num_samples * args.val_split))) if args.num_samples >= 5 else 0
    num_train = args.num_samples - num_val
    profile_str = str(args.profile) if args.profile else None

    tasks: list[tuple[int, int, str, str, str, str | None]] = []
    for i in range(args.num_samples):
        split = "train" if i < num_train else "val"
        tasks.append(
            (
                i,
                args.seed + i * 31,
                str(out_dir / "images" / split),
                str(out_dir / "labels" / split),
                split,
                profile_str,
            )
        )

    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            stats = list(pool.map(_worker_generate, tasks))
    else:
        stats = [_worker_generate(t) for t in tasks]

    yaml_path = write_dataset_yaml(out_dir)

    summary = {
        "num_samples": args.num_samples,
        "train": num_train,
        "val": num_val,
        "epiphone_lp_jr_ratio": round(
            sum(1 for s in stats if s["is_epiphone"]) / max(1, len(stats)), 3
        ),
        "fretwrap_ratio": round(
            sum(1 for s in stats if s["has_fretwrap"]) / max(1, len(stats)), 3
        ),
        "fretwrap_nut_occluded_ratio": round(
            sum(1 for s in stats if s["fretwrap_occludes_nut"]) / max(1, len(stats)), 3
        ),
        "hand_occluder_ratio": round(
            sum(1 for s in stats if s["has_hand"]) / max(1, len(stats)), 3
        ),
        "avg_visible_kps": round(sum(int(s["vis_kps"]) for s in stats) / max(1, len(stats)), 2),
        "avg_occluded_kps": round(sum(int(s["occ_kps"]) for s in stats) / max(1, len(stats)), 2),
        "avg_oob_kps": round(sum(int(s["oob_kps"]) for s in stats) / max(1, len(stats)), 2),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "dataset_yaml": str(yaml_path),
    }

    if args.grid is not None:
        profile = load_guitar_profile(args.profile)
        grid_path = render_sanity_grid(args.grid, profile=profile, seed=args.seed)
        summary["sanity_grid"] = str(grid_path)

    (out_dir / "stats.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
