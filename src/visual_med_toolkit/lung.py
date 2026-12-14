from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__
from .common import sha256, write_manifest


def detect_lung_nodule(input_path: Path, weights: Path, output_dir: Path, *, threshold: float = 0.02) -> dict[str, Any]:
    """Run the MONAI LUNA16 RetinaNet TorchScript bundle on a 3D NIfTI CT."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CT does not exist: {input_path}")
    if not weights.is_file():
        raise FileNotFoundError(f"TorchScript checkpoint does not exist: {weights}")
    if not 0 <= threshold <= 1:
        raise ValueError("--threshold must be in [0, 1].")
    try:
        import nibabel as nib
        import torch
        import monai
        from nibabel.processing import resample_to_output
        from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
        from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
    except ImportError as exc:
        raise RuntimeError("Install the isolated 3D detection profile (MONAI 1.6.2 and a compatible CPU PyTorch).") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    source_image = nib.load(str(input_path))
    if len(source_image.shape) != 3:
        raise ValueError(f"Expected one 3D CT volume; got shape {source_image.shape}.")
    image = nib.as_closest_canonical(source_image)
    target_spacing = (0.703125, 0.703125, 1.25)
    if not np.allclose(image.header.get_zooms()[:3], target_spacing, atol=1e-4) or not np.allclose(image.affine[:3, :3], np.diag(image.header.get_zooms()[:3]), atol=1e-4):
        image = resample_to_output(image, voxel_sizes=target_spacing, order=1)
    volume = np.clip((image.get_fdata(dtype=np.float32) + 1024.0) / 1324.0, 0.0, 1.0)

    network = torch.jit.load(str(weights), map_location="cpu").eval()
    anchors = AnchorGeneratorWithAnchorShape(
        feature_map_scales=[1, 2, 4],
        base_anchor_shapes=[[6, 8, 4], [8, 6, 5], [10, 10, 6]],
    )
    detector = RetinaNetDetector(network, anchors, spatial_dims=3, num_classes=1, size_divisible=[16, 16, 8]).eval()
    detector.set_target_keys(box_key="box", label_key="label")
    detector.set_box_selector_parameters(score_thresh=threshold, topk_candidates_per_level=1000, nms_thresh=0.22, detections_per_img=300)
    with torch.inference_mode():
        prediction = detector([torch.from_numpy(volume[None])])[0]
    boxes = prediction["box"].detach().cpu().numpy().reshape(-1, 2, 3)
    ras_mm = nib.affines.apply_affine(image.affine, boxes)
    scores = prediction["label_scores"].detach().cpu().numpy().astype(float).tolist()
    detections = [
        {"box_ras_mm": ras.reshape(-1).astype(float).tolist(), "box_model_voxel": vox.reshape(-1).astype(float).tolist(), "score": float(score), "label_id": 0}
        for ras, vox, score in zip(ras_mm, boxes, scores)
    ]
    output_path = output_dir / "predictions.json"
    doc: dict[str, Any] = {
        "schema_version": "1.0",
        "task": "3d_lung_nodule_detection",
        "tool": {"name": "MONAI LUNA16 RetinaNet Bundle", "version": str(monai.__version__), "checkpoint": str(weights.resolve()), "checkpoint_sha256": sha256(weights)},
        "input": {"path": str(input_path.resolve()), "format": "nii.gz" if input_path.name.lower().endswith(".nii.gz") else input_path.suffix.lower().lstrip("."), "sha256": sha256(input_path), "shape_voxels": list(source_image.shape), "spacing_mm": [float(x) for x in source_image.header.get_zooms()[:3]], "affine_ras": source_image.affine.tolist()},
        "preprocessing": ["canonical RAS orientation", "linear resampling to 0.703125 x 0.703125 x 1.25 mm when needed", "HU clip [-1024, 300]", "scale to [0, 1]"],
        "parameters": {"device": "cpu", "score_threshold": threshold, "nms_iou": 0.22, "max_detections": 300},
        "model_grid": {"shape_voxels": list(image.shape), "spacing_mm": [float(x) for x in image.header.get_zooms()[:3]], "affine_ras": image.affine.tolist()},
        "output": {"path": str(output_path.resolve()), "format": "json", "coordinate_system": "RAS physical", "units": "mm", "fields": ["box_ras_mm", "box_model_voxel", "score", "label_id"], "detections": detections},
        "runtime": {"device": "cpu", "wall_time_s": round(time.perf_counter() - started, 4), "peak_rss_mib": None, "package_version": __version__},
        "quality": {"status": "not_evaluated", "metrics": {}},
        "warnings": ["The bundle is an example and not for diagnostic use.", "Threshold and score are not clinically calibrated; full-scan CPU inference can approach/exceed a 4 GiB process-tree budget.", "Validate box mapping and FROC on target scans before any use."],
    }
    write_manifest(output_path, doc)
    write_manifest(output_dir / "manifest.json", doc)
    return {"output": str(output_path), "manifest": str(output_dir / "manifest.json"), "summary": doc}
