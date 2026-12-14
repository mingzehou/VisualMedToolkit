from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from . import __version__
from .common import sha256, write_manifest


CEPHA29_NAMES = [
    "A", "ANS", "Ar", "B", "Co", "Gn", "Go", "LIA", "LIT", "LMT", "LPM",
    "Li", "Ls", "Me", "N", "N`", "Or", "PNS", "Pn", "Po", "Pog", "Pog`",
    "R", "S", "Sn", "UIA", "UIT", "UMT", "UPM",
]


def detect_yolo(input_path: Path, weights: Path, output_dir: Path, *, confidence: float = 0.25, image_size: int = 640) -> dict[str, Any]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {input_path}")
    if not weights.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {weights}")
    if not 0 <= confidence <= 1:
        raise ValueError("--confidence must be in [0, 1].")
    if image_size <= 0:
        raise ValueError("--image-size must be positive.")
    try:
        from ultralytics import YOLO
        import ultralytics
    except ImportError as exc:
        raise RuntimeError("Install the optional detection extra: pip install -e '.[detection]'") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with Image.open(input_path) as source:
        image = source.convert("RGB")
        width, height = image.size
    prediction = YOLO(str(weights)).predict(str(input_path), device="cpu", conf=confidence, imgsz=image_size, verbose=False)[0]
    detections: list[dict[str, Any]] = []
    if prediction.boxes is not None:
        boxes = prediction.boxes.xyxy.cpu().numpy()
        scores = prediction.boxes.conf.cpu().numpy()
        classes = prediction.boxes.cls.cpu().numpy().astype(int)
        for box, score, cls in zip(boxes, scores, classes):
            x1, y1, x2, y2 = [float(v) for v in box]
            detections.append({"xyxy_px": [x1, y1, x2, y2], "score": float(score), "label_id": int(cls), "label": str(prediction.names[int(cls)])})
    out_json = output_dir / "predictions.json"
    doc: dict[str, Any] = {
        "schema_version": "1.0",
        "task": "detection",
        "tool": {"name": "Ultralytics YOLO", "version": str(ultralytics.__version__), "checkpoint": str(weights.resolve()), "checkpoint_sha256": sha256(weights)},
        "input": {"path": str(input_path.resolve()), "format": input_path.suffix.lower().lstrip("."), "sha256": sha256(input_path), "width_px": width, "height_px": height, "channels": "RGB"},
        "preprocessing": [f"Ultralytics model preprocessing; imgsz={image_size}"],
        "parameters": {"device": "cpu", "confidence_threshold": confidence, "image_size": image_size},
        "output": {"path": str(out_json.resolve()), "format": "json", "coordinate_system": "image_pixel; origin top-left; x right; y down", "units": "pixel", "fields": ["xyxy_px", "score", "label_id", "label"], "detections": detections},
        "runtime": {"device": "cpu", "wall_time_s": round(time.perf_counter() - started, 4), "peak_rss_mib": None, "package_version": __version__},
        "quality": {"status": "not_evaluated", "metrics": {}},
        "warnings": ["Detector score is not a calibrated probability.", "Research candidate only; validate on the target site, protocol and confirmed negative cases.", "Checkpoint is user-supplied and is not redistributed in this package."],
    }
    write_manifest(out_json, doc)
    write_manifest(output_dir / "manifest.json", {**doc, "output": {**doc["output"], "path": str(out_json.resolve())}})
    return {"output": str(out_json), "manifest": str(output_dir / "manifest.json"), "summary": doc}


def detect_cepha(input_path: Path, weights: Path, output_dir: Path) -> dict[str, Any]:
    """Run the 29-landmark INT8 ONNX model on one 2D cephalogram."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input image does not exist: {input_path}")
    if not weights.is_file():
        raise FileNotFoundError(f"ONNX checkpoint does not exist: {weights}")
    try:
        import onnxruntime as ort
        from scipy.ndimage import gaussian_filter
    except ImportError as exc:
        raise RuntimeError("Install the pinned landmark extra: pip install -e '.[landmark]'") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with Image.open(input_path) as source:
        image = source.convert("RGB")
    width, height = image.size
    resized = image.resize((768, 768), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = ((array - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
    session = ort.InferenceSession(str(weights), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    heatmaps = np.asarray(session.run([output_name], {input_name: tensor})[0][0], dtype=np.float32)
    if heatmaps.shape[0] != len(CEPHA29_NAMES):
        raise ValueError(f"Expected 29 landmark heatmaps, got {heatmaps.shape}.")

    points = []
    for name, heatmap in zip(CEPHA29_NAMES, heatmaps):
        smooth = np.log(np.clip(gaussian_filter(heatmap, sigma=2.0), 1e-6, None))
        flat_index = int(np.argmax(smooth))
        y, x = divmod(flat_index, smooth.shape[1])
        px, py = float(x), float(y)
        if 0 < x < smooth.shape[1] - 1 and 0 < y < smooth.shape[0] - 1:
            dx = 0.5 * (smooth[y, x + 1] - smooth[y, x - 1])
            dy = 0.5 * (smooth[y + 1, x] - smooth[y - 1, x])
            dxx = smooth[y, x + 1] - 2 * smooth[y, x] + smooth[y, x - 1]
            dyy = smooth[y + 1, x] - 2 * smooth[y, x] + smooth[y - 1, x]
            dxy = 0.25 * (smooth[y + 1, x + 1] - smooth[y + 1, x - 1] - smooth[y - 1, x + 1] + smooth[y - 1, x - 1])
            hessian = np.asarray([[dxx, dxy], [dxy, dyy]], dtype=np.float32)
            if abs(float(np.linalg.det(hessian))) > 1e-9:
                offset = -np.linalg.inv(hessian) @ np.asarray([dx, dy], dtype=np.float32)
                if np.all(np.abs(offset) < 1.0):
                    px, py = x + float(offset[0]), y + float(offset[1])
        px *= width / float(heatmap.shape[1])
        py *= height / float(heatmap.shape[0])
        response = float(np.max(heatmap))
        points.append({"name": name, "x_px": px, "y_px": py, "response": response, "within_image": bool(0 <= px < width and 0 <= py < height)})

    output_path = output_dir / "predictions.json"
    doc: dict[str, Any] = {
        "schema_version": "1.0",
        "task": "landmark_localization",
        "tool": {"name": "CEPHA29 INT8 ONNX", "version": str(ort.__version__), "checkpoint": str(weights.resolve()), "checkpoint_sha256": sha256(weights)},
        "input": {"path": str(input_path.resolve()), "format": input_path.suffix.lower().lstrip("."), "sha256": sha256(input_path), "width_px": width, "height_px": height, "channels": "RGB"},
        "preprocessing": ["RGB conversion", "bilinear resize to 768x768", "ImageNet mean/std normalization"],
        "parameters": {"device": "cpu", "heatmap_size": [192, 192], "decoder": "DARK, Gaussian sigma 2"},
        "output": {"path": str(output_path.resolve()), "format": "json", "coordinate_system": "image_pixel; origin top-left; x right; y down", "units": "pixel", "fields": ["landmarks[].name", "landmarks[].x_px", "landmarks[].y_px", "landmarks[].response", "landmarks[].within_image"], "landmarks": points},
        "runtime": {"device": "cpu", "wall_time_s": round(time.perf_counter() - started, 4), "peak_rss_mib": None, "package_version": __version__},
        "quality": {"status": "not_evaluated", "metrics": {}},
        "warnings": ["Per-landmark response is not a calibrated probability.", "Published/local audits found extreme landmark outliers despite coordinates inside image bounds; manually review every point and do not use for unattended measurements."],
    }
    write_manifest(output_path, doc)
    write_manifest(output_dir / "manifest.json", doc)
    return {"output": str(output_path), "manifest": str(output_dir / "manifest.json"), "summary": doc}
