# VisualMedToolkit 1.0.0

面向病灶检测与空间定位、医学图像恢复、跨模态合成三类任务的医学视觉计算工具包。提供统一 CLI（`visual-med`）、标准化 JSON manifest、分任务隔离依赖档案，收录 29 项候选工具的 I/O 规格卡，并封装 11 个可调用适配器 ID（9 项分场景推荐/基线工具 + 2 项同架构 YOLO 对照）。

## 1. 分场景推荐

| 场景 | 工具 ID | 实测表现 | 备注 |
|---|---|---|---|
| 2D 内镜息肉检测 | `polyp_yolo26s` | 权重 20.34 MB；CVC-ClinicDB 612 帧（全阳性）CPU 38.0 s / 476.6 MiB，IoU≥0.5 命中 500/612 | 另含同架构对照 `kvasir_yolo`、`true_colon_yolo` |
| 头影 29 点定位 | `cepha29_onnx` | 权重 29.7 MB；50 例 CPU 约 50 s / 278 MiB；单图 0.51 s | 50 例存在离群点，需人工复核 |
| 3D 肺结节检测 | `monai_luna16` | ROI（108×108×40）CPU 1.09 s / 738.2 MiB，输出 `box_ras_mm` 与 `box_model_voxel` | 完整扫描易触及 4 GiB 内存上限 |
| MRI 偏置场校正 | `sitk_n4` | 无权重；CPU 0.70 s / 66.7 MiB，保持输入网格 | 需同网格非空二值 mask |
| 厚层 MRI 重采样 | `sitk_bspline_baseline` | 无权重；CPU 0.06 s / 60.9 MiB | 确定性插值基线 |
| 通用 3D 平滑 | `sitk_diffusion` | 无权重；CPU 0.03 s / 61.3 MiB，保持输入网格 | 曲率各向异性扩散 |
| CT/MRI 去噪 | `bm4d` / `bm3d` | Mayo L506 八段 32×128×128 ROI 软组织 RMSE：BM4D 29.336 HU（8/8 优于 BM3D 31.663 HU，7/8 优于 RDDM 29.865 HU），658.2 MiB；BM3D 13 例 LIDC ROI 均值 29.0 s / 134.0 MiB | 上游 `bm3d`/`bm4d` 为非商业科研许可 |
| 脑 MRI → 合成 CT | `totalsynth` | SynthRAD2023 例 1BC021 全卷 CPU（5 折、2 线程）134.8 s / 2615.4 MiB；96×96×24 裁块 MAE/RMSE 11.216 / 36.526 HU（40 HU 基线 16.710 / 70.989 HU） | 外部多队列软组织 MAE 高于常数基线，仅限实验对照 |

## 2. 目录结构

- `src/visual_med_toolkit/catalog.json`：29 项候选工具的机器可读目录（含 `adapter_status`、`input`/`output`、实测证据）。
- `docs/候选工具I-O规格卡.md`：29 项候选的完整 I/O 与资源规格卡。
- `docs/工具分类与筛选.md`：三类任务的筛选对比与未验证项说明。
- `docs/接口与输出契约.md`：CLI 参数、坐标系与 manifest 字段定义。
- `examples/preflight/`：9 项推荐/基线工具通过 `visual-med run` 实跑的产物与汇总表。

## 3. 安装

要求 Python 3.11。不同深度学习框架存在依赖冲突，按任务创建独立虚拟环境，先装 `requirements/*.txt`，再以 `--no-deps -e .` 安装本包：

```powershell
py -3.11 -m venv .venv-core
.\.venv-core\Scripts\python.exe -m pip install --upgrade pip
.\.venv-core\Scripts\python.exe -m pip install -r .\requirements\core-py311.txt
.\.venv-core\Scripts\python.exe -m pip install --no-deps -e .
```

| 依赖文件 | 对应工具 | 说明 |
|---|---|---|
| `requirements/core-py311.txt` | `sitk_n4`、`sitk_bspline_baseline`、`sitk_diffusion` | 核心 I/O 与传统算法 |
| `requirements/detection-py311.txt` | `polyp_yolo26s`、`kvasir_yolo`、`true_colon_yolo` | 先装 CPU PyTorch |
| `requirements/landmark-py311.txt` | `cepha29_onnx` | ONNX Runtime CPU + SciPy |
| `requirements/lung-py311.txt` | `monai_luna16` | 先装 CPU PyTorch |
| `requirements/restoration-py311.txt` | `bm3d`、`bm4d` | NumPy 1.26 环境 |
| `requirements/crossmodal-py311.txt` | `totalsynth` | 先装 CPU PyTorch；NumPy 2.x 环境 |

## 4. 调用示例

模型权重不随包分发，调用时通过 `--weights` 传入本地路径（TotalSynth 由上游 CLI 自动拉取缓存）。

```powershell
visual-med list
visual-med inspect --input .\scan.nii.gz

# MRI 偏置场校正（mask 须与输入同网格）
visual-med run --tool sitk_n4 --input .\t1.nii.gz --mask .\brain_mask.nii.gz --out .\out\n4

# 厚层 MRI 重采样至 1 mm
visual-med run --tool sitk_bspline_baseline --input .\thick_t1.nii.gz --spacing-mm 1.0 --out .\out\bspline

# 2D 息肉检测
visual-med run --tool polyp_yolo26s --input .\frame.png --weights .\weights\detector.pt --confidence 0.25 --image-size 640 --out .\out\yolo

# 头影 29 点定位
visual-med run --tool cepha29_onnx --input .\ceph.png --weights .\weights\cepha.onnx --out .\out\cepha

# 3D 肺结节 ROI 检测
visual-med run --tool monai_luna16 --input .\lung_roi.nii.gz --weights .\weights\model.ts --threshold 0.02 --out .\out\lung

# BM4D 3D 去噪
visual-med run --tool bm4d --input .\volume.nii.gz --sigma 4 --intensity-unit HU --tile-shape 32 128 128 --overlap 8 16 16 --out .\out\bm4d

# TotalSynth 脑 MRI → sCT
visual-med run --tool totalsynth --input .\registered_mr.nii.gz --mode MR --ensemble 5 --tta 0 --max-voxels 100000 --cpu-threads 2 --out .\out\totalsynth
```

## 5. 测试与验证

```powershell
python -m pip install pytest
python -m pytest -q tests
python examples\run_smoke.py
```

`tests/test_toolkit_contract.py` 校验 29 项目录与规格卡锚点一致、几何保真、N4 网格检查、未实现 ID 拒绝及 preflight 产物完整性。复跑全部 9 项实跑脚本见 [`examples/preflight/README.md`](examples/preflight/README.md)。
