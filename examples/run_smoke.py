from __future__ import annotations

import json
import argparse
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from visual_med_toolkit.restore import restore


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-check the package using generated data only")
    parser.add_argument("--out", type=Path, help="Optional path to save the smoke result JSON")
    args = parser.parse_args()
    # A compact, deterministic phantom with a smooth multiplicative field.
    z, y, x = np.mgrid[-1:1:12j, -1:1:24j, -1:1:24j]
    phantom = (np.exp(-5 * (x * x + y * y + z * z)) * 900 + 30).astype(np.float32)
    bias = np.exp(0.25 * x + 0.12 * y).astype(np.float32)
    observed = phantom * bias
    mask = ((x * x + y * y + z * z) < 0.8).astype(np.uint8)
    image = sitk.GetImageFromArray(observed)
    image.SetSpacing((0.8, 0.8, 1.5))
    image.SetOrigin((12.0, -9.0, 3.0))
    mask_image = sitk.GetImageFromArray(mask)
    mask_image.CopyInformation(image)

    with tempfile.TemporaryDirectory(prefix="visual-med-smoke-") as temp:
        root = Path(temp)
        input_path, mask_path = root / "phantom.nii.gz", root / "mask.nii.gz"
        sitk.WriteImage(image, str(input_path), True)
        sitk.WriteImage(mask_image, str(mask_path), True)
        n4 = restore(input_path, root / "n4", method="n4", mask_path=mask_path, iterations=(5, 5))
        bspline = restore(input_path, root / "bspline", method="bspline", spacing_mm=1.0)
        n4_manifest = json.loads(Path(n4["manifest"]).read_text(encoding="utf-8"))
        bspline_manifest = json.loads(Path(bspline["manifest"]).read_text(encoding="utf-8"))
        assert Path(n4["output"]).is_file() and Path(bspline["output"]).is_file()
        assert n4_manifest["output"]["same_grid_as_input"] is True
        assert bspline_manifest["output"]["spacing_xyz_mm"] == [1.0, 1.0, 1.0]
        assert n4_manifest["output"]["all_finite"] and bspline_manifest["output"]["all_finite"]
        result = {
            "smoke_run": "passed",
            "fixture": {"shape_xyz": list(image.GetSize()), "spacing_xyz_mm": list(image.GetSpacing()), "mask_voxels": int(mask.sum())},
            "n4": {"call_completed": True, "same_grid": n4_manifest["output"]["same_grid_as_input"], "finite": n4_manifest["output"]["all_finite"], "wall_time_s": n4_manifest["runtime"]["wall_time_s"]},
            "bspline": {"call_completed": True, "spacing_xyz_mm": bspline_manifest["output"]["spacing_xyz_mm"], "finite": bspline_manifest["output"]["all_finite"], "wall_time_s": bspline_manifest["runtime"]["wall_time_s"]},
            "quality_interpretation": "Interface and geometry smoke check only; not model quality validation.",
        }
        rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered, encoding="utf-8")
        print(rendered, end="")


if __name__ == "__main__":
    main()
