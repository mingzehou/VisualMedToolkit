"""Acceptance tests for the public catalogue and standardized tool dispatcher.

The mutations these tests should catch are missing task coverage, a selected
tool without a runnable adapter contract, geometry loss in volume denoising,
or silently accepting an unknown tool identifier.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from visual_med_toolkit.catalog import get_catalog, get_tool
from visual_med_toolkit.dispatch import run_tool


class CatalogueContractTests(unittest.TestCase):
    def test_catalogue_exposes_all_three_requested_task_categories(self) -> None:
        catalog = get_catalog()
        self.assertEqual(
            [category["id"] for category in catalog["categories"]],
            ["detection_localization", "restoration", "cross_modal_synthesis"],
        )

    def test_each_selected_tool_has_io_evidence_and_a_packaging_state(self) -> None:
        catalog = get_catalog()
        entries = {tool["id"]: tool for category in catalog["categories"] for tool in category["entries"]}
        required = {"polyp_yolo26s", "cepha29_onnx", "monai_luna16", "sitk_n4", "sitk_bspline_baseline", "sitk_diffusion", "bm3d", "bm4d", "totalsynth"}
        self.assertTrue(required.issubset(entries))
        for tool_id in required:
            with self.subTest(tool=tool_id):
                tool = get_tool(tool_id)
                for field in ("input", "preprocessing", "output", "local_evidence", "constraints", "adapter_status"):
                    self.assertTrue(tool.get(field), f"{tool_id} is missing {field}")

    def test_all_29_catalogue_cards_have_required_io_fields(self) -> None:
        catalog = get_catalog()
        entries = [tool for category in catalog["categories"] for tool in category["entries"]]
        self.assertEqual(len(entries), 29)
        self.assertEqual(len({tool["id"] for tool in entries}), 29)
        for tool in entries:
            with self.subTest(tool=tool["id"]):
                for field in ("input", "preprocessing", "output", "local_evidence", "constraints", "adapter_status", "io_card"):
                    self.assertTrue(tool.get(field), f"{tool['id']} is missing {field}")
                for field in ("formats", "dimensions_channels", "size_geometry", "required_parameters"):
                    self.assertTrue(tool["input"].get(field), f"{tool['id']} is missing input.{field}")
                for field in ("container_dtype", "fields_semantics", "sample"):
                    self.assertTrue(tool["output"].get(field), f"{tool['id']} is missing output.{field}")

    def test_every_catalogue_entry_has_a_matching_io_card_anchor(self) -> None:
        cards = (Path(__file__).resolve().parents[1] / "docs" / "候选工具I-O规格卡.md").read_text(encoding="utf-8")
        anchors = set(re.findall(r'<a id="([^"]+)"></a>', cards))
        ids = {tool["id"] for category in get_catalog()["categories"] for tool in category["entries"]}
        self.assertEqual(anchors, ids)

    def test_cli_list_emits_utf8_catalogue_on_windows(self) -> None:
        package_root = Path(__file__).resolve().parents[1]
        completed = subprocess.run(
            [sys.executable, "-m", "visual_med_toolkit.cli", "list"],
            cwd=package_root,
            capture_output=True,
            check=True,
        )
        output = completed.stdout.decode("utf-8")
        for category in get_catalog()["categories"]:
            self.assertIn(category["label"], output)


class PreflightArtifactTests(unittest.TestCase):
    def test_all_recommended_adapters_have_real_cli_output_and_resource_records(self) -> None:
        root = Path(__file__).resolve().parents[1]
        preflight = root / "examples" / "preflight"
        summary = json.loads((preflight / "summary.json").read_text(encoding="utf-8"))
        expected = {
            "polyp_yolo26s", "cepha29_onnx", "monai_luna16", "sitk_n4",
            "sitk_bspline_baseline", "sitk_diffusion", "bm3d", "bm4d", "totalsynth",
        }
        self.assertEqual({row["tool_id"] for row in summary}, expected)
        for row in summary:
            with self.subTest(tool=row["tool_id"]):
                self.assertTrue(row["output_exists"], row["output"])
                self.assertEqual(len(row["output_sha256"]), 64)
                self.assertGreater(row["wall_time_s"], 0)
                self.assertGreater(row["peak_rss_mib"], 0)
                self.assertTrue(row["environment"].get("python"))
                self.assertTrue(row["environment"].get("packages"))
        manifest_ids = {
            json.loads(path.read_text(encoding="utf-8"))["tool"]["id"]
            for path in preflight.glob("*/manifest.json")
        }
        self.assertEqual(manifest_ids, expected)
        cepha = json.loads((preflight / "cepha29_onnx" / "predictions.json").read_text(encoding="utf-8"))
        self.assertEqual(len(cepha["output"]["landmarks"]), 29)
        lung = json.loads((preflight / "monai_luna16_roi" / "predictions.json").read_text(encoding="utf-8"))
        self.assertEqual(len(lung["output"]["detections"]), 4)
        synth_quality = json.loads((preflight / "totalsynth_synthrad_case2" / "quality.json").read_text(encoding="utf-8"))
        self.assertEqual(synth_quality["quality_status"], "single-case exploratory improvement over constant baseline on this fixed crop; not a general model approval")
        self.assertLess(synth_quality["metrics"]["totalsynth"]["mae_hu"], synth_quality["metrics"]["constant_40_hu_baseline"]["mae_hu"])


class DispatcherBehaviorTests(unittest.TestCase):
    def test_bm3d_returns_finite_nifti_on_original_physical_grid(self) -> None:
        try:
            import bm3d  # noqa: F401 - optional dependency under test
        except ImportError:
            self.skipTest("BM3D is an optional restoration dependency")
        # Hand-built fixture: 32x32x5 voxels, anisotropic spacing and a
        # non-zero origin. The expected geometry is independent of the adapter.
        z, y, x = np.mgrid[:5, :32, :32]
        clean = (100.0 + 20.0 * np.exp(-((x - 16) ** 2 + (y - 15) ** 2) / 70.0) + z).astype(np.float32)
        rng = np.random.default_rng(17)
        noisy = clean + rng.normal(0.0, 4.0, clean.shape).astype(np.float32)
        image = sitk.GetImageFromArray(noisy)
        image.SetSpacing((0.7, 0.7, 2.0))
        image.SetOrigin((12.0, -8.0, 4.0))

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "noisy.nii.gz"
            sitk.WriteImage(image, str(source), True)
            result = run_tool("bm3d", source, root / "out", sigma=4.0)
            output = sitk.ReadImage(result["output"])
            values = sitk.GetArrayFromImage(output)
            manifest = json.loads(Path(result["manifest"]).read_text(encoding="utf-8"))

        self.assertEqual(output.GetSize(), (32, 32, 5))
        np.testing.assert_allclose(output.GetSpacing(), (0.7, 0.7, 2.0), rtol=0, atol=1e-6)
        self.assertEqual(tuple(output.GetOrigin()), (12.0, -8.0, 4.0))
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue(manifest["output"]["same_grid_as_input"])
        self.assertEqual(manifest["quality"]["status"], "not_evaluated")
        self.assertEqual(manifest["tool"]["id"], "bm3d")

    def test_bm4d_returns_finite_volume_and_preserves_geometry(self) -> None:
        try:
            import bm4d  # noqa: F401 - optional dependency under test
        except ImportError:
            self.skipTest("BM4D is an optional restoration dependency")
        rng = np.random.default_rng(29)
        noisy = rng.normal(35.0, 3.0, (8, 16, 16)).astype(np.float32)
        image = sitk.GetImageFromArray(noisy)
        image.SetSpacing((0.8, 0.8, 2.5))
        image.SetOrigin((-18.0, 7.0, 34.0))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "noisy.nii.gz"
            sitk.WriteImage(image, str(source), True)
            result = run_tool(
                "bm4d", source, root / "out", sigma=3.0,
                tile_shape_zyx=(8, 16, 16), overlap_zyx=(0, 0, 0),
            )
            output = sitk.ReadImage(result["output"])
            manifest = json.loads(Path(result["manifest"]).read_text(encoding="utf-8"))
        values = sitk.GetArrayFromImage(output)
        self.assertTrue(np.isfinite(values).all())
        self.assertEqual(output.GetSize(), image.GetSize())
        np.testing.assert_allclose(output.GetSpacing(), image.GetSpacing(), rtol=0, atol=1e-6)
        self.assertEqual(output.GetOrigin(), image.GetOrigin())
        self.assertTrue(manifest["output"]["same_grid_as_input"])
        self.assertGreater(manifest["runtime"]["peak_rss_mib"], 0)

    def test_n4_rejects_mask_on_a_different_physical_grid(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image = sitk.Image([12, 12, 8], sitk.sitkFloat32)
            mask = sitk.Image([12, 12, 8], sitk.sitkUInt8)
            image.SetSpacing((1.0, 1.0, 2.0))
            mask.SetSpacing((1.0, 1.0, 2.0))
            image.SetOrigin((0.0, 0.0, 0.0))
            mask.SetOrigin((1.0, 0.0, 0.0))
            source, mask_path = root / "image.nii.gz", root / "mask.nii.gz"
            sitk.WriteImage(image, str(source), True)
            sitk.WriteImage(mask, str(mask_path), True)
            out = root / "out"
            with self.assertRaisesRegex(ValueError, "mask size/spacing/origin/direction"):
                run_tool("sitk_n4", source, out, mask_path=mask_path)
            self.assertFalse((out / "image.nii.gz").exists())

    def test_unknown_tool_is_rejected_before_creating_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "input.nii.gz"
            sitk.WriteImage(sitk.Image([8, 8, 8], sitk.sitkFloat32), str(source), True)
            output = root / "out"
            with self.assertRaisesRegex(ValueError, "Unknown tool"):
                run_tool("not-a-medical-tool", source, output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
