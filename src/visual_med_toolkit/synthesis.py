from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk

from . import __version__
from .common import sha256, write_manifest
from .io import image_record, same_grid


def synthesize_totalsynth(
    input_path: Path,
    output_dir: Path,
    *,
    mode: str = "MR",
    ensemble: int = 5,
    tta: int = 0,
    max_voxels: int = 100000,
    cpu_threads: int = 2,
) -> dict[str, Any]:
    """Invoke the official ImpactSynth/TotalSynth CLI as a research adapter."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input volume does not exist: {input_path}")
    if mode != "MR":
        raise ValueError("This adapter is configured for registered 3D MR to synthetic CT only (mode=MR).")
    if ensemble not in (1, 5) or tta < 0 or max_voxels <= 0 or cpu_threads <= 0:
        raise ValueError("Use ensemble 1 or 5, non-negative TTA, positive max-voxels and positive CPU threads.")
    try:
        import impact_synth_konfai
        package_version = getattr(impact_synth_konfai, "__version__", "1.9.0")
    except ImportError as exc:
        raise RuntimeError("Install the isolated cross-modal profile: pip install -e '.[crossmodal]'") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    input_image = sitk.ReadImage(str(input_path), sitk.sitkFloat32)
    if input_image.GetDimension() != 3 or input_image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError("TotalSynth requires a 3D, single-channel registered MR volume.")
    started = time.perf_counter()
    prediction_dir = output_dir / "prediction"
    command = [
        sys.executable, "-m", "impact_synth_konfai.cli", "synthesize", mode,
        "-i", str(input_path.resolve()), "-o", str(prediction_dir.resolve()),
        "--cpu", str(cpu_threads), "--ensemble", str(ensemble), "--tta", str(tta),
        "--max-voxels", str(max_voxels), "--output-format", "nii.gz",
    ]
    process = subprocess.run(command, text=True, capture_output=True)
    (output_dir / "cli.log").write_text(process.stdout + "\n" + process.stderr, encoding="utf-8")
    if process.returncode:
        failure = {
            "schema_version": "1.0", "task": "cross_modal_synthesis",
            "tool": {"name": "TotalSynth via ImpactSynth", "version": str(package_version)},
            "input": {"path": str(input_path.resolve()), "sha256": sha256(input_path)},
            "parameters": {"mode": mode, "ensemble": ensemble, "tta": tta, "max_voxels": max_voxels, "cpu_threads": cpu_threads},
            "runtime": {"device": "cpu", "wall_time_s": round(time.perf_counter() - started, 4)},
            "quality": {"status": "not_evaluated", "metrics": {}},
            "warnings": ["Upstream synthesis process failed; no prediction was accepted."],
            "error": {"return_code": process.returncode, "log": str((output_dir / "cli.log").resolve())},
        }
        write_manifest(output_dir / "manifest.json", failure)
        raise RuntimeError(f"TotalSynth CLI exited with code {process.returncode}; see {output_dir / 'cli.log'}")

    predictions = sorted(prediction_dir.rglob("*.nii.gz")) + sorted(prediction_dir.rglob("*.nii"))
    if not predictions:
        raise FileNotFoundError(f"TotalSynth returned without a NIfTI prediction; inspect {output_dir / 'cli.log'}")
    predicted_path = predictions[0]
    prediction_image = sitk.ReadImage(str(predicted_path), sitk.sitkFloat32)
    prediction_array = sitk.GetArrayViewFromImage(prediction_image)
    if not np.isfinite(prediction_array).all():
        raise ValueError("TotalSynth output contains non-finite values.")
    manifest = {
        "schema_version": "1.0",
        "task": "cross_modal_synthesis",
        "tool": {"name": "TotalSynth via ImpactSynth", "version": str(package_version), "checkpoint_sha256": None},
        "input": {"path": str(input_path.resolve()), "format": "nii.gz" if input_path.name.lower().endswith(".nii.gz") else input_path.suffix.lower().lstrip("."), "sha256": sha256(input_path), **image_record(input_image)},
        "preprocessing": ["Upstream ImpactSynth/TotalSynth preprocessing, registration assumptions, normalization and model-specific resampling"],
        "parameters": {"mode": mode, "ensemble": ensemble, "tta": tta, "max_voxels": max_voxels, "cpu_threads": cpu_threads},
        "output": {"path": str(predicted_path.resolve()), "format": "nii.gz", "sha256": sha256(predicted_path), "coordinate_system": "NIfTI physical geometry; verify against input and paired reference", "units": "nominal_HU_requires_calibration", "fields": ["float32 CT-like volume", "shape", "spacing", "origin", "direction"], **image_record(prediction_image), "same_grid_as_input": same_grid(input_image, prediction_image)},
        "runtime": {"device": "cpu", "wall_time_s": round(time.perf_counter() - started, 4), "peak_rss_mib": None, "package_version": __version__},
        "quality": {"status": "not_evaluated", "metrics": {}},
        "warnings": [
            "Research-only for registered source MR within the model's brain/protocol domain; output HU must be calibrated against a paired reference.",
            "Do not use for clinical decisions, radiotherapy planning, dose calculation, or as a replacement for acquired CT.",
            "The local evidence is small and split-dependent; compare against a simple HU baseline and audit lesions and registration on the target cohort.",
        ],
    }
    write_manifest(output_dir / "manifest.json", manifest)
    return {"output": str(predicted_path), "manifest": str(output_dir / "manifest.json"), "summary": manifest}
