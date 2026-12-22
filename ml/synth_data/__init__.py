"""Procedural synthetic fretboard dataset generator for FretSight."""

from ml.synth_data.generator import (
    FretboardSynthGenerator,
    SynthSample,
    render_sanity_grid,
)
from ml.synth_data.geometry import (
    GuitarProfileConfig,
    canonical_keypoints,
    fret_u,
    load_guitar_profile,
    project_points,
    string_v,
)

__all__ = [
    "FretboardSynthGenerator",
    "GuitarProfileConfig",
    "SynthSample",
    "canonical_keypoints",
    "fret_u",
    "load_guitar_profile",
    "project_points",
    "render_sanity_grid",
    "string_v",
]
