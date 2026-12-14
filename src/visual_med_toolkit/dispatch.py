from __future__ import annotations

import platform
import importlib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .catalog import get_tool
from .common import PeakRSSMonitor, write_manifest
from .detect import detect_cepha, detect_yolo
from .lung import detect_lung_nodule
from .restore import restore
from .synthesis import synthesize_totalsynth


def _environment_versions(tool_id: str) -> dict[str, str]:
    packages = ["numpy", "SimpleITK", "nibabel", "Pillow", "psutil"]
    if tool_id in {"polyp_yolo26s", "kvasir_yolo", "true_colon_yolo"}:
        packages.extend(["ultralytics", "torch"])
    elif tool_id == "cepha29_onnx":
        packages.extend(["onnxruntime", "scipy"])
    elif tool_id == "monai_luna16":
        packages.extend(["monai", "torch"])
    elif tool_id == "bm3d":
        packages.append("bm3d")
    elif tool_id == "bm4d":
        packages.extend(["bm4d", "scipy"])
    elif tool_id == "totalsynth":
        packages.extend(["impact-synth-konfai", "konfai", "torch"])
    found: dict[str, str] = {}
    for package in packages:
        try:
            if package == "torch":
                found[package] = str(importlib.import_module("torch").__version__)
            else:
                found[package] = version(package)
        except PackageNotFoundError:
            continue
    return found


def _required_path(kwargs: dict[str, Any], key: str, tool_id: str) -> Path:
    value = kwargs.pop(key, None)
    if value is None:
        raise ValueError(f"Tool {tool_id} requires --{key.replace('_', '-')}.")
    return Path(value)


def _invoke(tool_id: str, input_path: Path, output_dir: Path, kwargs: dict[str, Any]) -> dict[str, Any]:
    if tool_id in {"polyp_yolo26s", "kvasir_yolo", "true_colon_yolo"}:
        return detect_yolo(
            input_path,
            _required_path(kwargs, "weights", tool_id),
            output_dir,
            confidence=float(kwargs.pop("confidence", 0.25)),
            image_size=int(kwargs.pop("image_size", 640)),
        )
    if tool_id == "cepha29_onnx":
        return detect_cepha(input_path, _required_path(kwargs, "weights", tool_id), output_dir)
    if tool_id == "monai_luna16":
        return detect_lung_nodule(input_path, _required_path(kwargs, "weights", tool_id), output_dir, threshold=float(kwargs.pop("threshold", 0.02)))
    if tool_id == "totalsynth":
        return synthesize_totalsynth(
            input_path,
            output_dir,
            mode=str(kwargs.pop("mode", "MR")),
            ensemble=int(kwargs.pop("ensemble", 5)),
            tta=int(kwargs.pop("tta", 0)),
            max_voxels=int(kwargs.pop("max_voxels", 100000)),
            cpu_threads=int(kwargs.pop("cpu_threads", 2)),
        )
    if tool_id in {"sitk_n4", "sitk_bspline_baseline", "sitk_diffusion", "bm3d", "bm4d"}:
        method = {
            "sitk_n4": "n4",
            "sitk_bspline_baseline": "bspline",
            "sitk_diffusion": "diffusion",
            "bm3d": "bm3d",
            "bm4d": "bm4d",
        }[tool_id]
        if method == "n4":
            allowed = {"mask_path", "iterations"}
        elif method == "bspline":
            allowed = {"spacing_mm"}
        elif method in {"bm3d", "bm4d"}:
            allowed = {"sigma", "intensity_unit"}
            if method == "bm4d":
                allowed.update({"tile_shape_zyx", "overlap_zyx"})
        else:
            allowed = set()
        call_options = {key: value for key, value in kwargs.items() if key in allowed and value is not None}
        return restore(input_path, output_dir, method=method, **call_options)
    raise ValueError(f"Tool is catalogued but the dispatcher is not implemented: {tool_id}")


def run_tool(tool_id: str, input_path: Path, output_dir: Path, **kwargs: Any) -> dict[str, Any]:
    """Run a catalogued adapter and finalize its shared manifest measurements."""
    tool = get_tool(tool_id)  # Reject unknown IDs before creating any files.
    if tool.get("adapter_status") not in {"bundled", "optional_dependency"}:
        raise ValueError(f"Tool is catalogued but has no callable adapter: {tool_id} ({tool['adapter_status']})")
    options = dict(kwargs)
    with PeakRSSMonitor() as monitor:
        result = _invoke(tool_id, Path(input_path), Path(output_dir), options)
    summary = result["summary"]
    summary.setdefault("tool", {})["id"] = tool_id
    summary.setdefault("runtime", {})["peak_rss_mib"] = monitor.peak_mib
    summary["runtime"].setdefault("environment", {
        "python": platform.python_version(),
        "packages": _environment_versions(tool_id),
    })
    manifest_path = Path(result["manifest"])
    write_manifest(manifest_path, summary)
    # Detection outputs are themselves JSON result documents; keep both files in sync.
    output_path = Path(result["output"])
    if output_path.suffix.lower() == ".json" and output_path != manifest_path:
        write_manifest(output_path, summary)
    result["summary"] = summary
    return result
