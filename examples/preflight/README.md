# 统一入口实跑记录（Preflight）

本目录保存 9 项分场景推荐/基线工具通过 `visual-med run` 实跑的产物，包括输出图像或 `predictions.json`、`manifest.json` 及汇总表 [`summary.json`](summary.json)。输入样本与权重取自原研究工程目录，未随包复制。

## 实跑汇总

| 工具 ID | 测试输入 | 输出与验证结果 | 耗时 (s) | 峰值 RSS (MiB) |
|---|---|---|---:|---:|
| `polyp_yolo26s` | 537×530 内镜 RGB + 20.34 MB 权重 | 1 个像素框（`xyxy_px`） | 1.81 | 478.2 |
| `cepha29_onnx` | 1935×2400 头影片 + INT8 ONNX | 29 个命名关键点（`x_px, y_px`） | 0.51 | 268.7 |
| `monai_luna16` | 108×108×40 3D CT ROI + TorchScript | 4 个候选框（`box_ras_mm` / `box_model_voxel`） | 1.09 | 738.2 |
| `sitk_n4` | 48×48×40 偏置 MRI + 同网格 mask | 有限值 `float32` NIfTI，网格不变 | 0.70 | 66.7 |
| `sitk_bspline_baseline` | 厚层 MRI → 1 mm | 64×64×64 有限值 NIfTI，新网格写入 manifest | 0.06 | 60.9 |
| `sitk_diffusion` | 32×24×8 噪声 CT | 有限值 `float32` NIfTI，网格不变 | 0.03 | 61.3 |
| `bm3d` | 48×48×40 噪声 MRI（`sigma=4`） | 有限值 `float32` NIfTI，网格不变 | 18.93 | 121.4 |
| `bm4d` | 32×24×8 噪声 CT（`sigma=4`） | 有限值 `float32` NIfTI，网格不变 | 2.09 | 115.8 |
| `totalsynth` | 224×262×167 配准脑 MR（1BC021，5 折） | 同网格 CT-like NIfTI；96×96×24 配对裁块（全裁块 221,184 体素）MAE/RMSE = 11.216 / 36.526 HU，对照 40 HU 常数基线 16.710 / 70.989 HU | 134.77 | 2615.4 |

除 `totalsynth` 附带独立脚本 [`evaluate_totalsynth.py`](evaluate_totalsynth.py) 计算的单病例配对裁块指标（见 `totalsynth_synthrad_case2/quality.json`）外，其余条目仅验证接口可调用、数值有限与空间几何契约，配对质量评价见上层研究报告。

## 复跑方式

在已准备原研究工程样本、权重及对应隔离环境的前提下执行：

```powershell
$env:VISUAL_MED_TOOLKIT_SOURCE = 'D:\path\to\visual_med_toolkit_eval'
.\examples\preflight\run_preflight.ps1
```

脚本会校验所需样本与权重存在，依次调用全部 9 项适配器并将结果写入 `examples/preflight/rerun/`。
