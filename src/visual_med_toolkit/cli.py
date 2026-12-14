from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .catalog import get_catalog
from .dispatch import run_tool


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="visual-med", description="Standardized adapters for selected medical CV tools")
    commands = root.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List all candidates, selections, I/O contracts, and adapter status")

    run = commands.add_parser("run", help="Run a tool by its stable ID from `visual-med list`")
    run.add_argument("--tool", required=True)
    run.add_argument("--input", required=True, type=Path)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--weights", type=Path)
    run.add_argument("--mask", type=Path)
    run.add_argument("--sigma", type=float)
    run.add_argument("--intensity-unit", default="input_units")
    run.add_argument("--spacing-mm", type=float, default=1.0)
    run.add_argument("--iterations", default="30,20")
    run.add_argument("--threshold", type=float, default=0.02)
    run.add_argument("--confidence", type=float, default=0.25)
    run.add_argument("--image-size", type=int, default=640)
    run.add_argument("--ensemble", type=int, default=5)
    run.add_argument("--tta", type=int, default=0)
    run.add_argument("--max-voxels", type=int, default=100000)
    run.add_argument("--cpu-threads", type=int, default=2)
    run.add_argument("--mode", default="MR")
    run.add_argument("--tile-shape", nargs=3, type=int, default=(32, 128, 128), metavar=("Z", "Y", "X"))
    run.add_argument("--overlap", nargs=3, type=int, default=(8, 16, 16), metavar=("Z", "Y", "X"))

    inspect = commands.add_parser("inspect", help="Inspect a NIfTI volume's grid and intensity range")
    inspect.add_argument("--input", required=True, type=Path)

    restore_parser = commands.add_parser("restore", help="Run a standardized restoration adapter directly")
    restore_parser.add_argument("--input", required=True, type=Path)
    restore_parser.add_argument("--out", required=True, type=Path)
    restore_parser.add_argument("--method", choices=("n4", "bspline", "diffusion", "bm3d", "bm4d"), required=True)
    restore_parser.add_argument("--mask", type=Path)
    restore_parser.add_argument("--spacing-mm", type=float, default=1.0)
    restore_parser.add_argument("--iterations", default="30,20")
    restore_parser.add_argument("--sigma", type=float)
    restore_parser.add_argument("--intensity-unit", default="input_units")
    restore_parser.add_argument("--tile-shape", nargs=3, type=int, default=(32, 128, 128), metavar=("Z", "Y", "X"))
    restore_parser.add_argument("--overlap", nargs=3, type=int, default=(8, 16, 16), metavar=("Z", "Y", "X"))

    detect = commands.add_parser("detect-yolo", help="Convenience alias for a user-supplied Ultralytics checkpoint")
    detect.add_argument("--input", required=True, type=Path)
    detect.add_argument("--weights", required=True, type=Path)
    detect.add_argument("--out", required=True, type=Path)
    detect.add_argument("--confidence", type=float, default=0.25)
    detect.add_argument("--image-size", type=int, default=640)
    return root


def _iterations(text: str) -> tuple[int, ...]:
    try:
        values = tuple(int(value.strip()) for value in text.split(",") if value.strip())
    except ValueError as exc:
        raise SystemExit("--iterations must be comma-separated positive integers") from exc
    if not values or any(value <= 0 for value in values):
        raise SystemExit("--iterations must contain positive integers")
    return values


def _print_result(tool_id: str, result: dict) -> None:
    print(json.dumps({
        "tool": tool_id,
        "output": result["output"],
        "manifest": result["manifest"],
        "runtime": result["summary"]["runtime"],
        "quality": result["summary"]["quality"],
        "warnings": result["summary"]["warnings"],
    }, ensure_ascii=False, indent=2))


def main() -> None:
    # Keep JSON catalog output portable when Windows starts Python with a legacy console code page.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    args = parser().parse_args()
    if args.command == "list":
        print(json.dumps(get_catalog(), ensure_ascii=False, indent=2))
        return
    if args.command == "inspect":
        import numpy as np
        import SimpleITK as sitk
        image = sitk.ReadImage(str(args.input))
        array = sitk.GetArrayViewFromImage(image)
        print(json.dumps({
            "path": str(args.input.resolve()),
            "size_xyz_voxels": image.GetSize(),
            "spacing_xyz_mm": image.GetSpacing(),
            "origin_lps_mm": image.GetOrigin(),
            "direction_lps": image.GetDirection(),
            "pixel_type": image.GetPixelIDTypeAsString(),
            "value_range": [float(np.min(array)), float(np.max(array))],
            "all_finite": bool(np.isfinite(array).all()),
        }, ensure_ascii=False, indent=2))
        return
    if args.command == "run":
        kwargs = {
            "weights": args.weights,
            "mask_path": args.mask,
            "sigma": args.sigma,
            "intensity_unit": args.intensity_unit,
            "spacing_mm": args.spacing_mm,
            "iterations": _iterations(args.iterations),
            "threshold": args.threshold,
            "confidence": args.confidence,
            "image_size": args.image_size,
            "ensemble": args.ensemble,
            "tta": args.tta,
            "max_voxels": args.max_voxels,
            "cpu_threads": args.cpu_threads,
            "mode": args.mode,
            "tile_shape_zyx": tuple(args.tile_shape),
            "overlap_zyx": tuple(args.overlap),
        }
        result = run_tool(args.tool, args.input, args.out, **kwargs)
        _print_result(args.tool, result)
        return
    if args.command == "restore":
        tool_id = {"n4": "sitk_n4", "bspline": "sitk_bspline_baseline", "diffusion": "sitk_diffusion", "bm3d": "bm3d", "bm4d": "bm4d"}[args.method]
        result = run_tool(
            tool_id, args.input, args.out, mask_path=args.mask,
            spacing_mm=args.spacing_mm, iterations=_iterations(args.iterations),
            sigma=args.sigma, intensity_unit=args.intensity_unit,
            tile_shape_zyx=tuple(args.tile_shape), overlap_zyx=tuple(args.overlap),
        )
        _print_result(args.method, result)
        return
    result = run_tool("polyp_yolo26s", args.input, args.out, weights=args.weights, confidence=args.confidence, image_size=args.image_size)
    _print_result("polyp_yolo26s", result)


if __name__ == "__main__":
    main()

