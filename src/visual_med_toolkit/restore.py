from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk

from .io import base_manifest, image_record, same_grid, sha256, write_manifest


def restore(
    input_path: Path,
    output_dir: Path,
    *,
    method: str,
    mask_path: Path | None = None,
    spacing_mm: float = 1.0,
    iterations: tuple[int, ...] = (30, 20),
    sigma: float | None = None,
    intensity_unit: str = "input_units",
    tile_shape_zyx: tuple[int, int, int] = (32, 128, 128),
    overlap_zyx: tuple[int, int, int] = (8, 16, 16),
) -> dict[str, Any]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {input_path}")
    if not (input_path.suffix.lower() == ".nii" or input_path.name.lower().endswith(".nii.gz")):
        raise ValueError("Input must be NIfTI (.nii or .nii.gz).")
    if method not in {"n4", "bspline", "diffusion", "bm3d", "bm4d"}:
        raise ValueError(f"Unsupported method: {method}")
    if method == "n4" and mask_path is None:
        raise ValueError("N4 requires --mask with a same-grid binary mask.")
    if method == "bspline" and spacing_mm <= 0:
        raise ValueError("--spacing-mm must be positive.")
    if method in {"bm3d", "bm4d"} and (sigma is None or sigma < 0):
        raise ValueError(f"{method.upper()} requires a non-negative --sigma in the input intensity units.")
    if method == "bm4d" and any(tile <= overlap or overlap < 0 for tile, overlap in zip(tile_shape_zyx, overlap_zyx)):
        raise ValueError("BM4D tile dimensions must be greater than their non-negative overlaps.")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "image.nii.gz"
    manifest_path = output_dir / "manifest.json"
    started = time.perf_counter()
    image = sitk.ReadImage(str(input_path))
    if image.GetDimension() != 3:
        raise ValueError(f"Restoration adapters require a 3D image; received {image.GetDimension()}D.")
    if image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("Restoration adapters require a single-channel scalar image.")
    image = sitk.Cast(image, sitk.sitkFloat32)
    parameters: dict[str, Any] = {}
    warnings: list[str] = []

    if method == "n4":
        assert mask_path is not None
        if not mask_path.is_file():
            raise FileNotFoundError(f"Mask does not exist: {mask_path}")
        mask = sitk.ReadImage(str(mask_path), sitk.sitkUInt8)
        if not same_grid(image, mask):
            raise ValueError("N4 mask size/spacing/origin/direction must match the input image.")
        if int(sitk.GetArrayViewFromImage(mask).sum()) == 0:
            raise ValueError("N4 mask is empty.")
        corrector = sitk.N4BiasFieldCorrectionImageFilter()
        corrector.SetMaximumNumberOfIterations(list(iterations))
        result = corrector.Execute(image, mask)
        parameters = {"mask_path": str(mask_path.resolve()), "mask_sha256": sha256(mask_path), "iterations": list(iterations)}
        warnings.append("MRI relative intensity only; output is not HU and must be reviewed for the target sequence.")
    elif method == "bspline":
        source_spacing = image.GetSpacing()
        target_spacing = [float(spacing_mm)] * image.GetDimension()
        output_size = [max(1, round((n - 1) * old / new) + 1) for n, old, new in zip(image.GetSize(), source_spacing, target_spacing)]
        result = sitk.Resample(image, output_size, sitk.Transform(), sitk.sitkBSpline, image.GetOrigin(), target_spacing, image.GetDirection(), 0.0, sitk.sitkFloat32)
        parameters = {"target_spacing_mm_xyz": target_spacing, "interpolator": "B-spline"}
        warnings.append("Resampling changes grid density; it does not recover acquired spatial information. Treat as an interpolation baseline.")
    else:
        source = sitk.GetArrayFromImage(image).astype(np.float32, copy=False)
        if method == "diffusion":
            result = sitk.CurvatureAnisotropicDiffusion(image, timeStep=0.03125, conductanceParameter=3.0, numberOfIterations=5)
            parameters = {"time_step": 0.03125, "conductance": 3.0, "iterations": 5}
            warnings.append("Generic edge-preserving smoothing only; no protocol-specific quality gain is guaranteed.")
        elif method == "bm3d":
            try:
                import bm3d
            except ImportError as exc:
                raise RuntimeError("Install the pinned restoration extra to run BM3D: pip install -e '.[restoration]'") from exc
            filtered = np.empty_like(source)
            for z_index, plane in enumerate(source):
                if sigma == 0:
                    filtered[z_index] = plane
                else:
                    filtered[z_index] = bm3d.bm3d(plane, sigma_psd=float(sigma))
            result = sitk.GetImageFromArray(filtered)
            result.CopyInformation(image)
            parameters = {"sigma_input_units": float(sigma), "slice_axis": "axial (z)", "intensity_unit": intensity_unit}
            warnings.extend([
                "BM3D filters slices independently; it does not model through-plane correlations.",
                "Upstream BM3D package is restricted to non-commercial scientific and educational use; verify current terms before reuse.",
            ])
        else:
            try:
                import bm4d
            except ImportError as exc:
                raise RuntimeError("Install the pinned restoration extra to run BM4D: pip install -e '.[restoration]'") from exc
            filtered = _bm4d_tiled(source, float(sigma), tile_shape_zyx, overlap_zyx, bm4d)
            result = sitk.GetImageFromArray(filtered)
            result.CopyInformation(image)
            parameters = {"sigma_input_units": float(sigma), "intensity_unit": intensity_unit, "tile_shape_zyx": list(tile_shape_zyx), "overlap_zyx": list(overlap_zyx)}
            warnings.extend([
                "BM4D processes overlapping 3D tiles; verify seam quality for the chosen tile and overlap sizes.",
                "Upstream BM4D package is restricted to non-commercial scientific and educational use; verify current terms before reuse.",
            ])

    result = sitk.Cast(result, sitk.sitkFloat32)
    output_array = sitk.GetArrayViewFromImage(result)
    if not np.isfinite(output_array).all():
        raise ValueError("Output contains non-finite voxel values.")
    sitk.WriteImage(result, str(output_path), True)

    tool_name = {"bm3d": "BM3D (bm3d package)", "bm4d": "BM4D (bm4d package)"}.get(method, f"SimpleITK {method}")
    manifest = base_manifest(task="restoration", tool=tool_name, input_path=input_path, parameters=parameters, started=started)
    # Replace source details with the exact image object used for inference.
    manifest["input"].update(image_record(image))
    manifest["output"] = {
        "path": str(output_path.resolve()),
        "format": "nii.gz",
        "sha256": sha256(output_path),
        "coordinate_system": "LPS physical geometry preserved by SimpleITK",
        "units": "relative_intensity" if method in {"n4", "bspline", "diffusion"} else intensity_unit,
        "fields": ["float32 voxel array", "size", "spacing_mm", "origin_mm", "direction"],
        **image_record(result),
        "same_grid_as_input": same_grid(image, result),
    }
    manifest["runtime"]["wall_time_s"] = round(time.perf_counter() - started, 4)
    manifest["warnings"] = warnings
    write_manifest(manifest_path, manifest)
    return {"output": str(output_path), "manifest": str(manifest_path), "summary": manifest}


def _tile_starts(length: int, width: int, overlap: int) -> list[int]:
    if length <= width:
        return [0]
    stride = width - overlap
    starts = list(range(0, length - width + 1, stride))
    if starts[-1] != length - width:
        starts.append(length - width)
    return starts


def _bm4d_tiled(
    volume: np.ndarray,
    sigma: float,
    tile_shape: tuple[int, int, int],
    overlap: tuple[int, int, int],
    bm4d_module: Any,
) -> np.ndarray:
    """Apply BM4D in bounded-memory overlapping z/y/x tiles and average overlaps."""
    if sigma == 0:
        return volume.copy()
    accum = np.zeros(volume.shape, dtype=np.float64)
    counts = np.zeros(volume.shape, dtype=np.uint16)
    starts_by_axis = [
        _tile_starts(n, tile, ov)
        for n, tile, ov in zip(volume.shape, tile_shape, overlap)
    ]
    for z0 in starts_by_axis[0]:
        for y0 in starts_by_axis[1]:
            for x0 in starts_by_axis[2]:
                z1, y1, x1 = (min(n, start + tile) for n, start, tile in zip(volume.shape, (z0, y0, x0), tile_shape))
                src_slices = (slice(z0, z1), slice(y0, y1), slice(x0, x1))
                tile_data = volume[src_slices]
                # BM4D needs enough support on every axis. Reflect-pad small edge inputs,
                # then crop the filtered result back to the exact source tile.
                pad_width = tuple((0, max(0, 8 - n)) for n in tile_data.shape)
                padded = np.pad(tile_data, pad_width, mode="reflect") if any(after for _, after in pad_width) else tile_data
                denoised = np.asarray(bm4d_module.bm4d(padded, sigma_psd=sigma), dtype=np.float32)
                denoised = denoised[tuple(slice(0, n) for n in tile_data.shape)]
                accum[src_slices] += denoised
                counts[src_slices] += 1
    if np.any(counts == 0):
        raise RuntimeError("Internal BM4D tiling left uncovered voxels.")
    return (accum / counts).astype(np.float32)
