from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate one TotalSynth result against its paired SynthRAD crop and constant-HU baseline.")
    parser.add_argument("--data-root", type=Path, default=Path(os.environ["VISUAL_MED_TOOLKIT_SOURCE"]) if os.environ.get("VISUAL_MED_TOOLKIT_SOURCE") else None, help="Source evaluation project root")
    parser.add_argument("--preflight-root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    if args.data_root is None or not args.data_root.is_dir():
        raise SystemExit("Pass --data-root or set VISUAL_MED_TOOLKIT_SOURCE to the source project root.")

    case = args.data_root / "samples" / "focused" / "synthrad_case2"
    result_dir = args.preflight_root / "totalsynth_synthrad_case2"
    manifest_path = result_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prediction_path = Path(manifest["output"]["path"])
    required = [prediction_path, case / "crop_ct.nii.gz", case / "crop_mask.nii.gz"]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f"Required evaluation file is missing: {path}")

    reference = sitk.ReadImage(str(case / "crop_ct.nii.gz"), sitk.sitkFloat32)
    mask_image = sitk.ReadImage(str(case / "crop_mask.nii.gz"), sitk.sitkUInt8)
    prediction = sitk.ReadImage(str(prediction_path), sitk.sitkFloat32)
    if (mask_image.GetSize() != reference.GetSize() or mask_image.GetSpacing() != reference.GetSpacing() or mask_image.GetOrigin() != reference.GetOrigin() or mask_image.GetDirection() != reference.GetDirection()):
        raise ValueError("Reference crop and evaluation mask are not on the same physical grid.")
    if not np.isfinite(sitk.GetArrayViewFromImage(prediction)).all():
        raise ValueError("TotalSynth prediction contains non-finite values.")
    registered = sitk.Resample(prediction, reference, sitk.Transform(3, sitk.sitkIdentity), sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    predicted = sitk.GetArrayFromImage(registered).astype(np.float64)
    truth = sitk.GetArrayFromImage(reference).astype(np.float64)
    mask = sitk.GetArrayFromImage(mask_image) > 0
    if not mask.any():
        raise ValueError("Evaluation mask is empty.")

    def metrics(values: np.ndarray) -> dict[str, float | int]:
        error = values[mask] - truth[mask]
        return {"mae_hu": float(np.mean(np.abs(error))), "rmse_hu": float(np.sqrt(np.mean(error * error))), "n_voxels": int(mask.sum())}

    quality = {
        "dataset": "SynthRAD2023 training case 1BC021, fixed 96x96x24 crop and provided mask",
        "evaluation": "TotalSynth full-volume output resampled in physical space onto paired CT crop grid with linear interpolation; metrics only where crop mask>0",
        "model": manifest["tool"]["name"],
        "parameters": manifest["parameters"],
        "prediction_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
        "paired_crop_grid": {"size_xyz": reference.GetSize(), "spacing_xyz_mm": reference.GetSpacing(), "origin_lps_mm": reference.GetOrigin(), "direction_lps": reference.GetDirection()},
        "metrics": {"totalsynth": metrics(predicted), "constant_40_hu_baseline": metrics(np.full_like(predicted, 40.0))},
        "quality_status": "single-case exploratory improvement over constant baseline on this fixed crop; not a general model approval",
        "limitations": ["one paired case and one small crop only", "training-split sample; overlap with upstream development data is unknown", "HU and registration errors may dominate", "not clinical, radiotherapy-planning, dose-calculation, or diagnostic evidence"],
    }
    (result_dir / "quality.json").write_text(json.dumps(quality, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest["quality"] = {
        "status": "single_case_exploratory",
        "metrics": {
            "mae_hu": quality["metrics"]["totalsynth"]["mae_hu"],
            "rmse_hu": quality["metrics"]["totalsynth"]["rmse_hu"],
            "constant_40_hu_baseline_mae_hu": quality["metrics"]["constant_40_hu_baseline"]["mae_hu"],
            "constant_40_hu_baseline_rmse_hu": quality["metrics"]["constant_40_hu_baseline"]["rmse_hu"],
            "n_voxels": quality["metrics"]["totalsynth"]["n_voxels"],
        },
        "evaluation_file": "quality.json",
        "scope": "single fixed crop from one training-split case; exploratory only",
    }
    manifest["warnings"] = list(dict.fromkeys(manifest.get("warnings", []) + quality["limitations"]))
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    summary_path = args.preflight_root / "summary.json"
    summary = []
    for item in sorted(args.preflight_root.glob("*/manifest.json")):
        record = json.loads(item.read_text(encoding="utf-8"))
        output_record = record.get("output", {})
        output_path = Path(output_record.get("path", ""))
        if not output_path.is_file():
            raise FileNotFoundError(f"Manifest output does not exist: {output_path}")
        row = {
            "tool_id": record.get("tool", {}).get("id") or {"monai_luna16_roi": "monai_luna16", "sitk_bspline": "sitk_bspline_baseline", "totalsynth_synthrad_case2": "totalsynth"}.get(item.parent.name, item.parent.name),
            "tool": record.get("tool", {}).get("name"),
            "input": record.get("input", {}).get("path"),
            "output": str(output_path),
            "output_exists": True,
            "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
            "wall_time_s": record.get("runtime", {}).get("wall_time_s"),
            "peak_rss_mib": record.get("runtime", {}).get("peak_rss_mib"),
            "environment": record.get("runtime", {}).get("environment", {}),
            "output_grid": {key: output_record[key] for key in ("size_xyz_voxels", "spacing_xyz_mm", "origin_lps_mm", "direction_lps", "same_grid_as_input") if key in output_record},
            "detection_count": len(output_record.get("detections", [])) if "detections" in output_record else None,
            "landmark_count": len(output_record.get("landmarks", [])) if "landmarks" in output_record else None,
            "quality": quality if (record.get("tool", {}).get("id") == "totalsynth" or item.parent.name.startswith("totalsynth_")) else record.get("quality"),
        }
        summary.append(row)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(quality["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
