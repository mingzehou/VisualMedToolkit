$ErrorActionPreference = 'Stop'
if (-not $env:VISUAL_MED_TOOLKIT_SOURCE) {
    throw 'Set VISUAL_MED_TOOLKIT_SOURCE to the source project root before running this validation script.'
}
$src = $env:VISUAL_MED_TOOLKIT_SOURCE
$pkg = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$pre = Join-Path $PSScriptRoot 'rerun'
New-Item -ItemType Directory -Force -Path $pre | Out-Null
$focused = Join-Path $src 'envs\focused\Scripts\python.exe'
$cpu = Join-Path $src 'envs\cpu\Scripts\python.exe'
$yolo = Join-Path $src 'envs\ultralytics_8_4_226\Scripts\python.exe'
$sample = Join-Path $src 'samples\focused'

function Invoke-Toolkit {
    param([string]$Interpreter, [string[]]$Arguments)
    & $Interpreter @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Adapter invocation failed using ${Interpreter}: $($Arguments -join ' ')" }
}
$weights = Join-Path $src 'weights\focused\polypregime_yolo26s_polypgen_seed88_best.pt'
$cepha = Join-Path $src 'cache\focused\cepha.onnx'
$lung = Join-Path $src 'cache\focused\monai\models\model.ts'
foreach ($file in @($focused,$cpu,$yolo,(Join-Path $sample 'polyp_image.png'),$weights,(Join-Path $sample 'ceph.png'),$cepha,(Join-Path $sample 'lung_roi.nii.gz'),$lung,(Join-Path $sample 'mr_bias.nii.gz'),(Join-Path $sample 'mr_mask.nii.gz'),(Join-Path $sample 'mr_thick.nii.gz'),(Join-Path $sample 'ct_noise.nii.gz'),(Join-Path $sample 'mr_noise.nii.gz'),(Join-Path $sample 'synthrad_case2\mr_impact_registered.nii.gz'))) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "Required preflight input is missing: $file" }
}
Invoke-Toolkit -Interpreter $yolo -Arguments @('-m','visual_med_toolkit.cli','run','--tool','polyp_yolo26s','--input',(Join-Path $sample 'polyp_image.png'),'--weights',$weights,'--out',(Join-Path $pre 'polyp_yolo26s'))
Invoke-Toolkit -Interpreter $focused -Arguments @('-m','visual_med_toolkit.cli','run','--tool','cepha29_onnx','--input',(Join-Path $sample 'ceph.png'),'--weights',$cepha,'--out',(Join-Path $pre 'cepha29_onnx'))
Invoke-Toolkit -Interpreter $cpu -Arguments @('-m','visual_med_toolkit.cli','run','--tool','monai_luna16','--input',(Join-Path $sample 'lung_roi.nii.gz'),'--weights',$lung,'--out',(Join-Path $pre 'monai_luna16_roi'))
Invoke-Toolkit -Interpreter $focused -Arguments @('-m','visual_med_toolkit.cli','run','--tool','sitk_n4','--input',(Join-Path $sample 'mr_bias.nii.gz'),'--mask',(Join-Path $sample 'mr_mask.nii.gz'),'--out',(Join-Path $pre 'sitk_n4'))
Invoke-Toolkit -Interpreter $focused -Arguments @('-m','visual_med_toolkit.cli','run','--tool','sitk_bspline_baseline','--input',(Join-Path $sample 'mr_thick.nii.gz'),'--spacing-mm','1','--out',(Join-Path $pre 'sitk_bspline'))
Invoke-Toolkit -Interpreter $focused -Arguments @('-m','visual_med_toolkit.cli','run','--tool','sitk_diffusion','--input',(Join-Path $sample 'ct_noise.nii.gz'),'--out',(Join-Path $pre 'sitk_diffusion'))
Invoke-Toolkit -Interpreter $focused -Arguments @('-m','visual_med_toolkit.cli','run','--tool','bm3d','--input',(Join-Path $sample 'mr_noise.nii.gz'),'--sigma','4','--intensity-unit','arbitrary_mri_units','--out',(Join-Path $pre 'bm3d'))
Invoke-Toolkit -Interpreter $focused -Arguments @('-m','visual_med_toolkit.cli','run','--tool','bm4d','--input',(Join-Path $sample 'ct_noise.nii.gz'),'--sigma','4','--intensity-unit','HU','--tile-shape','16','32','32','--overlap','4','8','8','--out',(Join-Path $pre 'bm4d'))
Invoke-Toolkit -Interpreter $cpu -Arguments @('-m','visual_med_toolkit.cli','run','--tool','totalsynth','--input',(Join-Path $sample 'synthrad_case2\mr_impact_registered.nii.gz'),'--mode','MR','--ensemble','5','--tta','0','--max-voxels','100000','--cpu-threads','2','--out',(Join-Path $pre 'totalsynth_synthrad_case2'))
& $focused (Join-Path $PSScriptRoot 'evaluate_totalsynth.py') --data-root $src --preflight-root $pre
if ($LASTEXITCODE -ne 0) { throw 'TotalSynth quality evaluation failed.' }

