from __future__ import annotations

import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk

from . import __version__
from .common import sha256, write_manifest


def image_record(image: sitk.Image) -> dict[str, Any]:
    array = sitk.GetArrayViewFromImage(image)
    return {
        "size_xyz_voxels": list(image.GetSize()),
        "spacing_xyz_mm": [float(x) for x in image.GetSpacing()],
        "origin_lps_mm": [float(x) for x in image.GetOrigin()],
        "direction_lps": [float(x) for x in image.GetDirection()],
        "pixel_type": image.GetPixelIDTypeAsString(),
        "value_range": [float(np.min(array)), float(np.max(array))],
        "all_finite": bool(np.isfinite(array).all()),
    }


def same_grid(left: sitk.Image, right: sitk.Image, tolerance: float = 1e-5) -> bool:
    return (
        left.GetSize() == right.GetSize()
        and np.allclose(left.GetSpacing(), right.GetSpacing(), atol=tolerance, rtol=0)
        and np.allclose(left.GetOrigin(), right.GetOrigin(), atol=tolerance, rtol=0)
        and np.allclose(left.GetDirection(), right.GetDirection(), atol=tolerance, rtol=0)
    )


def base_manifest(*, task: str, tool: str, input_path: Path, parameters: dict[str, Any], started: float) -> dict[str, Any]:
    image = sitk.ReadImage(str(input_path))
    image_format = "nii.gz" if input_path.name.lower().endswith(".nii.gz") else input_path.suffix.lower().lstrip(".")
    return {
        "schema_version": "1.0",
        "task": task,
        "tool": {"name": tool, "version": "SimpleITK " + sitk.Version_VersionString(), "checkpoint_sha256": None},
        "input": {"path": str(input_path.resolve()), "format": image_format, "sha256": sha256(input_path), **image_record(image)},
        "preprocessing": [],
        "parameters": parameters,
        "output": {},
        "runtime": {"device": "cpu", "wall_time_s": round(time.perf_counter() - started, 4), "peak_rss_mib": None, "python": platform.python_version(), "package_version": __version__},
        "quality": {"status": "not_evaluated", "metrics": {}},
        "warnings": [],
    }
