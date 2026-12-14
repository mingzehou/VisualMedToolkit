# 候选工具 I/O 规格卡（29 项）

每张卡包含五部分：版本与来源、调用方式、资源实测、输入规格（格式、维度、空间元数据、是否自带预处理、必需参数）、输出规格（载体、字段语义、实测样例）。

- 卡内“调用方式”记录的是原研究工程（`visual_med_toolkit_eval`）中的复现命令；已封装工具的统一命令见文末“统一封装入口”。
- 入包状态以 `catalog.json` 的 `adapter_status` 为准。

| 类别 | 卡片 |
|---|---|
| 检测与定位（8） | MONAI LUNA16、Kvasir YOLO、YOLO26-S、TRUE-Colon YOLO、MedROV、BioViL-T、CephTrace v4、CEPHA29 |
| 恢复、去噪与超分（16） | SynthSR、TESLA、B-spline、DIPY NLM、ANTs NLM、Filter2Noise、YADO、FONDUE_LT、SimpleITK N4、ANTs N4、SimpleITK 扩散、RDDM、BM3D、BM4D、scikit-image NLM、bm3dornl |
| 跨模态合成（5） | TotalSynth/ImpactSynth、YODA、HACA3+、MaskGAN、Med2Transformer |

### <a id="monai_luna16"></a>

MONAI LUNA16 RetinaNet（3D病灶检测 · 研究候选）
- **仓库/文档链接 & 最新版本**：[MONAI Bundle v0.6.10](https://huggingface.co/MONAI/lung_nodule_ct_detection)，公共TorchScript 83,784,539 bytes；v0.6.10于2025-06-30只更新metadata，含权重的v0.6.9仓库包最后提交于2025-03-26。权重SHA-256 `68AFD1ED4BE8D01196D575D13931DAB24CC50D46A74528A47D54496BA29E2583`。模型页下载量不跟踪、无托管推理Provider，显示1个微调和1个Space，广泛采用证据有限。
- **调用方式**：Python/TorchScript；本地入口`python scripts/focused/nodule.py --out results/focused/nodule`。
- **部署与资源实测**：隔离CPU Torch/MONAI依赖；权重83.8MB；ROI 9.527s/704.9MiB。全扫描低内存adapter 27窗1031.5s/约2.80GiB RSS，SEG严格框IoU质量较差；官方512×512×192窗CPU首窗峰值4.03GiB，触及本机4GiB上限，无输出。GPU未使用。
- **质量与使用边界**：Bundle文档报告LUNA16 fold-0验证mAP(IoU0.10–0.50)=0.852、mAR0.998，但不是独立队列。metadata将其界定为示例、非诊断用途；本机官方窗口质量因4GiB上限未完成。
- **安装方式**：隔离Torch环境按MONAI官方CPU依赖安装；本机MONAI 1.6.2。需要固定并审查Torch版本，不要安装CUDA wheel。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：本wrapper接收`.nii.gz`；底层Bundle基于Tensor/MetaTensor。
- **图像维度与通道**：3D单通道CT。
- **尺寸与空间元数据要求**：必须有可解释affine；该模型路径重采样到0.703125×0.703125×1.25mm与RAS，输入肺ROI尺寸26×26×17。
- **是否自带预处理**：部分自带；wrapper完成RAS、重采样、HU截断[-1024,300]、归一化[0,1]。
- **其他必需入参**：任务对应lung nodule；阈值及框坐标映射由adapter配置。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：JSON浮点数组。
- **字段/数值物理含义**：`box_ras_mm`格式`[xmin,ymin,zmin,xmax,ymax,zmax]`，另有`box_model_voxel`、score、label、affine。mm坐标为RAS；score未校准。
- **本地实测真实输出样例**：`results/focused/nodule/output.json`首框`[-95.697,-29.621,-110.469,-91.945,-25.899,-106.779]`，score `0.195235`；ROI预测4框。

### <a id="kvasir_yolo"></a>

Kvasir YOLO（2D息肉检测 · 新候选对照备选）
- **仓库/文档链接 & 最新版本**：[训练仓库](https://github.com/Muhammad-Huzzaifa/colonoscopy-polyp-detection)；YOLOv8m Kvasir-SEG `exp1_baseline/best.pt` 于2026-10-30上传，52,033,938 bytes；SHA-256 `b87a4e50703ff82f5824c231fc108dbaf1e97dcdfbaea5b8111c2cecf5dc0b11`。模型Hub元数据显示无明确权重license标签。Ultralytics本地最新隔离CPU环境8.4.226（2026-12-02）；其CVC 612帧逐框输出与原8.4.223完全一致。
- **调用方式**：Ultralytics Python API；`YOLO(path).predict(img, device="cpu")`；复现`python scripts/focused/polyp.py`。
- **部署与资源实测**：隔离pip环境；52MB权重；8.4.226在CVC-ClinicDB 612帧外部序列探针CPU墙钟101.571s、峰RSS620.3MiB；8.4.223同一权重/输入逐框分数完全一致。另24帧PolypGen历史探针@0.25命中7/12、1/12标注空帧出框；非临床阴性。
- **安装方式**：`pip install ultralytics==8.4.226`（独立CPU venv）；首次下载52MB checkpoint。
- **许可/采用核验**：作者Hub未给权重license标签；Ultralytics官方声明其训练模型默认AGPL-3.0。具体模型repo当前0 HF likes/0 downloads，来源GitHub仓库0 stars/0 forks；本地仍保留研究基线，不作广泛采用或可闭源打包声明。详见许可与采用审计。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：本wrapper PNG，Ultralytics支持常见图像。
- **图像维度与通道**：2D RGB，样本537×530×3。
- **尺寸与空间元数据要求**：任意像素尺寸；无医学物理坐标/spacing。
- **是否自带预处理**：部分自带；内部letterbox到640并恢复坐标，调用者不需手动缩放。
- **其他必需入参**：置信阈值；类别固定polyp。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：JSON；浮点像素框、分数、字符串label。
- **字段/数值物理含义**：xyxy像素坐标，原点左上、x向右、y向下；score[0,1]。
- **本地实测真实输出样例**：框`[343.872,152.841,439.336,258.715]`，score `0.951007`；掩膜框IoU `0.80791`。

### <a id="polyp_yolo26s"></a>

PolypRegimeBench YOLO26-S（2D息肉检测 · 低资源研究首选候选）
- **仓库/文档链接 & 最新版本**：[官方PolypRegimeBench代码](https://github.com/AI-for-Medicine-and-Health/polyp-regime-bench)；[官方模型与权重索引](https://huggingface.co/AI-for-Medicine-and-Health/polyp-regime-bench-models)。PolypGen WLI `pretrained_aug10x / seed88 / yolo26_s`权重20,340,463 bytes，模型候选于2026-10发布；本地SHA256 `1862e9829cc88a241cdfc9d8c0f5058361b0b5f526504e67dc4798e40e1da368`。Ultralytics隔离CPU环境8.4.226（2026-12-02发布）。上游代码仓库未发现LICENSE文件；模型卡限定研究/教育用途，商业需出版方书面授权。
- **调用方式**：Python API：`YOLO(weights).predict(image, device="cpu", imgsz=640, conf=0.001)`；本地逐图分数后处理支持冻结阈值。
- **部署与资源实测**：`pip install ultralytics==8.4.226`；无需GPU、单模型权重20.34MB、无token。CVC-ClinicDB外部源612帧CPU墙钟38.029s、峰值进程RSS476.6MiB（模型加载+推理）；中位单帧预测59.9ms。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：PNG/JPEG等Ultralytics支持的2D图像；可输入RGB内镜帧。
- **图像维度与通道**：单张2D RGB；本次CVC图像均384×288，原始测试分辨率不变。
- **尺寸与空间元数据要求**：可变宽高；内部letterbox到640×640，推理结果框映射回原始像素坐标。无CT/MR体素spacing或RAS/LPS物理坐标。
- **是否自带预处理**：部分自带；Ultralytics做读取、letterbox和张量预处理；调用方需提供合理RGB图像，不负责DICOM解码、窗宽窗位或视频抽帧策略。
- **其他必需入参**：checkpoint路径、`device`、`imgsz`及`conf`；文本prompt不参与该单类模型。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：Ultralytics Python `Results`对象，`boxes.xyxy / boxes.conf / boxes.cls`为浮点框、置信度和类别；本地wrapper保存逐图JSON。
- **字段/数值物理含义**：框为原图像素`[x1,y1,x2,y2]`，不是毫米坐标；score处于0–1但未经校准；本模型类别显示为`item`，不能直接当自然语言病灶置信标签。
- **本地实测真实输出样例**：CVC图像`id=1`，mask派生参考框`[40,155,264,280]`；实测预测框`[80.012, 167.43, 265.297, 279.942]`，score `0.9098`、与mask派生框IoU `0.7355`。在612个阳性图、共同score阈值0.25时mask-bbox IoU≥0.5命中500/612，另有116个未匹配框和112帧未命中；29序列cluster-bootstrap recall区间0.726–0.896。所有真值框由分割mask自动外接，未读片复核；数据无阴性帧，不能估特异度或临床FPR。

### <a id="true_colon_yolo"></a>

TRUE-Colon YOLOv8m（息肉病灶检测 · 研究级多seed备选）
- **仓库/文档链接 & 最新版本**：[TRUE-Colon仓库](https://github.com/sdoerrich97/true-colon)，[seed0](https://huggingface.co/sdoerrich97/true_colon_yolov8m_realcolon_s0)、[seed42](https://huggingface.co/sdoerrich97/true_colon_yolov8m_realcolon_s42)、[seed123](https://huggingface.co/sdoerrich97/true_colon_yolov8m_realcolon_s123)。三个官方模型卡于2026-08更新；属于新训练协议/checkpoint，底层是off-the-shelf YOLOv8，不是新检测架构。三权重AGPL-3.0。
- **调用方式**：Ultralytics Python `YOLO(weight).predict(image, device="cpu", conf=0.001, imgsz=640)`；可用`python scripts/focused/runner.py polyp_truecolon_seed0_old36_yolov8m polyp_audit yolo --input samples/focused/polypgen_audit_expanded/manifest.json --weights cache/focused/true_colon_yolov8m_realcolon_s0.pt`复跑；切换manifest/weight/out参数即可逐项复跑。固定阈值与多seed汇总由`python envs/true_colon/Scripts/python.exe scripts/focused/polyp_true_colon_yolov8m_seed_robustness.py --root . --target-fpr 0.045 --tolerance 0.005 --out results/focused/polyp_true_colon_yolov8m_seed_robustness`计算。
- **部署与资源实测**：CPU，Ultralytics 8.4.223，seed0 52,024,267 bytes、seed42 52,024,267 bytes、seed123 103,832,394 bytes；三seed C5分别校准、C6冻结测试。新增seed0三组运行总92.36秒、峰RSS626.2 MiB；seed123三组总86.40秒、峰RSS673.4 MiB；seed42三组36/210/260帧分别6.62/35.13/43.79秒、峰RSS626.0/608.1/596.4 MiB。无需GPU。
- **安装方式**：隔离环境`pip install ultralytics==8.4.223`；下载选定的官方`model.pt`到本地权重路径。许可要求需按AGPL-3.0评估。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：调用wrapper为PNG；Ultralytics还可接收常见栅格图像/视频源。
- **图像维度与通道**：单帧2D RGB；实测样本含1280×720等尺寸。
- **尺寸与空间元数据要求**：可接受不同像素尺寸，推理缩放至640×640模型输入并回映射到原帧；不读取医学DICOM空间、病人坐标或spacing。
- **是否自带预处理**：部分自带；Ultralytics处理缩放/letterbox和像素坐标映射，调用者需提供解码后的正常RGB帧。
- **其他必需入参**：类别固定`lesion`；confidence阈值（本地底层输出保存floor=0.001，再由C5选择并锁定各seed操作点）。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：本地wrapper JSON；每条框含`xyxy_px`、`score`、`label`、对可用框真值另算的`iou`。
- **字段/数值物理含义**：`xyxy_px=[x1,y1,x2,y2]`是原始图像像素坐标（左上为原点、x向右、y向下），不是mm/RAS/LPS；`score`为模型置信分数[0,1]，尚未临床校准；标签为`lesion`。
- **本地实测真实输出样例**：seed0在PolypGen原帧1280×720返回框`[645.399,49.578,1015.518,351.948]`，score`0.832568`，对该帧参考框IoU`0.48677`；该例未达到IoU0.5。
- **质量等级**：研究对照，不作临床推荐。三seed在同一C6精选帧上AP50为0.329/0.367/0.403；frame-tier Recall使用IoU>0而非IoU50，严格IoU50阳性帧命中33/90、40/90、42/90。详见三seed真值与阈值审计和详细质量报告。

### <a id="medrov"></a>

MedROV（开放词汇检测 · 研究备选，非低内存主力）
- **仓库/文档链接 & 最新版本**：[WACV 2026仓库](https://github.com/toobatehreem/MedROV)，README要求Python 3.10、Torch 1.13.1类依赖隔离。
- **调用方式**：YOLOWorld `set_classes([prompt])` + `predict()`；复现`python scripts/focused/medrov.py`。
- **部署与资源实测**：权重104MB；CPU成功。24帧动态原提示批次19.571s/2882.6MiB且阳性0/12；`normalize_eval`批次20.286s/2891.8MiB，@0.25为7/12阳性、3/12阴性帧出框。内置类别批次14.799s/1910.3MiB，@0.25为6/12阳性、3/12阴性标注帧出框。四种近义提示词的命中和误报差异较大，结果见质量审计报告；不能视为稳定的开放词汇定位性能。
- **安装方式**：官方推荐Python 3.10、`pip install -e .`、`pip install open_clip_torch==2.23.0 transformers==4.35.2`；本地以官方仓库内Ultralytics源码路径加载，建议独立隔离，Torch/Transformers锁版本。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：wrapper PNG；公开代码以图像输入。
- **图像维度与通道**：2D RGB。
- **尺寸与空间元数据要求**：模型内部缩放；不含患者affine/spacing。
- **是否自带预处理**：部分自带，YOLOWorld预处理和坐标映射。
- **其他必需入参**：文本类别提示字符串（本次`polyp`）。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：JSON arrays。
- **字段/数值物理含义**：图像像素xyxy与模型分数；本次为空，不输出置信声明。
- **坐标语义补充**：框是原始2D图像像素坐标，原点为图像左上角，`[x1,y1,x2,y2]`；不是患者RAS/LPS毫米坐标，输入无affine/spacing。
- **本地实测真实输出样例**：`{"prompt":"polyp","hw":[530,537],"xyxy_px":[],"scores":[],"class_ids":[]}`。单图漏检；不能归纳总体效果。

### <a id="biovil_t"></a>

BioViL-T（胸片短语相似图 · 接口备选）
- **仓库/文档链接 & 最新版本**：[Microsoft模型与官方实现](https://github.com/microsoft/hi-ml/blob/main/hi-ml-multimodal/src/health_multimodal/vlp/inference_engine.py)，当前本地hi-ml代码。
- **调用方式**：`python scripts/focused/runner.py biovil_cxr biovil`，参数`--prompt "lung opacity"`。
- **部署与资源实测**：CPU 13.708秒/1362MiB左右，六图pointing批次峰值约1361MiB；追加六图global提示评分整批41.867秒，三例No Finding代理评分24.819秒，GPU未用。缓存权重约551MB。
- **安装方式**：隔离cpu环境hi-ml-multimodal与Transformers 4.39.3。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：本次胸片PNG，官方API也支持JPEG/DICOM读取。
- **图像维度与通道**：2D单通道胸片，转模型输入张量；本次质量样本为1024×1024。
- **尺寸与空间元数据要求**：输入可为常见2D胸片栅格，模型内部resize/crop；本次带框质量审计输入1024×1024，返回heatmap与输入同尺寸像素坐标，无患者mm/affine输出。
- **是否自带预处理**：是，原图到固定crop和patch embedding；crop外位置以NaN填充。
- **其他必需入参**：胸片影像和短语`lung opacity`。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：similarity.npy、valid_mask.npy与JSON。
- **字段/数值物理含义**：patch-text相似度，非置信概率；23.4375% crop外NaN为有效域语义，score必须和mask一同消费；peak_pixel为NumPy(row,column)。
- **坐标语义补充**：heatmap/peak使用输入栅格像素坐标，原点为左上角；`peak_pixel=[row,column]`，不是患者物理坐标，无RAS/LPS毫米框。
- **本地实测真实输出样例**：六张1024×1024 NIH带框阳性图的heatmap均回到输入像素网格；pointing 6/6、pixel AUROC均值/中位数0.929/0.960、等面积top-score IoU均值0.463。逐例真实数组/坐标见聚合JSON；heatmap数值为相似度而非置信概率，valid_mask必须随结果消费。

### <a id="cephtrace_v4"></a>

CephTrace v4（头影关键点 · 高内存研究备选）
- **仓库/文档链接 & 最新版本**：[GitHub](https://github.com/sidwiz/cephtrace-research)，v4 ONNX权重合计约257MB，2026维护。
- **调用方式**：ONNX Runtime CPU；`python scripts/focused/ceph.py`。
- **部署与资源实测**：依赖ONNX Runtime及模型包；单图约7.166s/2312.3MiB；同一9例批次54.882s/2356.8MiB，CPU。
- **安装方式**：`pip install onnxruntime pillow numpy scipy`并取GitHub源码与7个ONNX；本机通过源码包加载而非安装桌面应用。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：PNG/JPEG；本次以NIfTI切片导出PNG。
- **图像维度与通道**：2D灰度，转模型所需张量。
- **尺寸与空间元数据要求**：本例1935×2400；内部多阶段resize，不能直接保留NIfTI空间元数据。
- **是否自带预处理**：是，内部预处理及回投至原图像素。
- **其他必需入参**：无。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：JSON，25 landmarks。
- **字段/数值物理含义**：`x,y`为原图像素，x右y下；置信标签非校准临床概率；无RAS/LPS患者坐标。
- **本地实测真实输出样例**：点S `(834.537,994.243)`，confidence_score `0.83485`。同一9例、171点共用参考核验MRE `10.682mm`、median `1.420mm`、SDR@2 `57.3%`、最大 `90.05mm`；极端误差与较好median并存，疑有点名语义映射风险，不能把该小样结果视作独立验证。

### <a id="cepha29_onnx"></a>

CEPHA29 INT8 ONNX（头影关键点 · 研究备选）
- **仓库/文档链接 & 最新版本**：[Hugging Face模型卡](https://huggingface.co/MuhammadNabeelSh/cephalometry-landmarks)，INT8权重29,745,715 bytes，许可CC BY 4.0。
- **调用方式**：ONNX Runtime CPU；`python scripts/focused/runner.py cepha29 cepha29`。
- **部署与资源实测**：onnxruntime、Pillow、NumPy、SciPy；单图1.146s/243.8MiB；9例整批7.331s/282.1MiB；权重29.7MB。作者模型卡称在 Cephalometry Studio 浏览器描点中复用，并以Aariz/CEPHA29训练；作者报告150例valid MRE 1.24mm（不能视为本机外部结果）。
- **安装方式**：`pip install onnxruntime==1.26.0 pillow numpy scipy`；Windows CPU wheel可用，29.7MB ONNX。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：wrapper PNG/JPEG。
- **图像维度与通道**：灰度转3通道RGB。
- **尺寸与空间元数据要求**：内部768×768输入，模型热图192×192；需核对横竖方向，未接收spacing。
- **是否自带预处理**：是，官方harness resize/归一化并DARK解码，wrapper将坐标缩放回原图。
- **其他必需入参**：无；模型固定29点标签顺序。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：JSON点表，浮点像素坐标与响应分数。
- **字段/数值物理含义**：`x,y`是像素坐标(x右y下)，非mm，不是RAS/LPS；通道顺序依模型卡。
- **本地实测真实输出样例**：输出heatmap `[29,192,192]`，每点返回原图像素坐标及heatmap响应分数；点A约`(1382.609,1625.567)`，分数`0.90842`。新增9例、171点外部小样 MRE `3.576mm`、SDR@2mm `53.8%`；病例001/400的UL点误差84.80/132.96mm，分数均为`0.084`。探索性地以响应分数<0.1标记，共4/171点，其中捕获两例严重UL错位；该阈值尚未校准，不能作为安全门。须人工复核。逐点结果 · 聚合指标 · [CEPHA29模型卡](https://huggingface.co/MuhammadNabeelSh/cephalometry-landmarks)

### <a id="synthsr"></a>

SynthSR / pySynthSR（脑MRI超分与对比合成 · 研究用途）
- **仓库/文档链接 & 最新版本**：[pySynthSR](https://github.com/neurolabusc/py_synthsr)；本机模型为SynthSR_v10、53.08MB；原方法论文为2021年，独立包装最近提交2025-08-17（Apache-2.0，更新重点是现代Python/TensorFlow兼容，并非新一代权重）。本地模型SHA-256及新旧核验见审计JSON。FreeSurfer 8.2.0于2026发布的SuperSynth是新路线，但官方资源建议24–32GB RAM，不适用当前低内存默认部署。
- **调用方式**：CLI `py_synthsr --i input.nii.gz --o output.nii.gz --threads 2 --cpu`；本次wrapper输出`results/focused/synthsr/image.nii.gz`。
- **部署与资源实测**：隔离TensorFlow环境；53.1MB权重；旧小裁块36.720s/757.7MiB；新 IXI 配对上下文裁块9.847s/3752MiB CPU；全体积在本机约4GiB RSS保护限额退出。
- **安装方式**：专用环境安装`tensorflow==2.15.1 nibabel==5.4.2 numpy==1.26.4`及官方pySynthSR CLI；TF Windows版本与CPU wheel有约束，避免与Torch/NumPy 2.x环境混装。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：NIfTI。
- **图像维度与通道**：脑部3D MRI，单通道/序列。
- **尺寸与空间元数据要求**：可处理非等距厚层/分辨率；本例64×64×22，spacing1×1×3mm。
- **是否自带预处理**：是，内部空间统一、强度处理、切片增强。
- **其他必需入参**：脑MRI；`--ct`只适用于模型预设CT输出路径，不可将CT模式误解为定量sCT。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：NIfTI浮点体数据。
- **字段/数值物理含义**：本次输出64×64×66、1mm RAS；范围0–255；合成T1样式，不保留原始MRI定量强度或HU。affine起点z移动约1mm，不能笼统声称原affine完整保留。
- **合成风险**：模型生成的是合成对比度/超分影像，不能用于判定原始病灶是否存在或消失；本地样例观察到输出网格/affine与输入不完全一致及切片连续性变化（`slice_jump_mean=16.0125`），下游定量或配准前必须显式核对物理网格并评估层间连续性。
- **本地实测真实输出样例**：原FLAIR接口样例`same_grid=false`、`slice_jump_mean=16.0125`。另用 IXI sub-002 同病例T1配对；拟合后RMSE37.80仍劣于插值23.11。新增sub-012..015四例、96×96×64小裁块、严格同subject输入与参考复测，同ROI拟合RMSE均值46.871，插值基线28.329，SynthSR 0/4胜；5.33–5.36秒/例，RSS 1.73GiB。模型输出范围0–255，参考MRI为-39.39至293.06；重采样前预测网格162×162×100，参考160×160×96，affine原点有偏移。配对指标与局限见质量审计报告。

### <a id="tesla"></a>

TESLA（官方IXI T2配对验证 · CPU）
- **仓库/文档链接 & 最新版本**：[官方代码仓](https://github.com/yoonseokchoi-ai/TESLA)标注MICCAI 2025 Oral；[官方TESLA IXI测试HDF5](https://huggingface.co/datasets/yoonseokchoi/tesla-ixi)含1000张配对切片。采用度核验快照为GitHub 5 stars/1 fork/8 commits；[checkpoint HF仓](https://huggingface.co/yoonseokchoi/tesla-ckpts)下载量未跟踪且没有托管推理服务，数据集页显示最近月37次下载（不能等同模型调用量），故目前是近期研究成果而非已证明广泛采用的底座。许可上，GitHub API未识别正式LICENSE（README仅有MIT徽标），checkpoint HF仓也无license元数据；重新分发/商业纳入前需向权利方确认。本地分散抽取20张及经典插值基线所需数组共Range下载9.76MB，不取整包；样本index见JSON和采用度记录。
- **调用方式**：`python scripts/focused/runner.py tesla_ixi_latest20 tesla --input samples/focused/tesla_official_pairs_20.npz --checkpoint cache/focused/tesla/tesla-epoch=0099.ckpt`；统计：`python scripts/focused/summarize_tesla_ixi_20.py`。
- **部署与资源实测**：当前epoch99在20张输入上CPU 485.044秒 / 1273.8MiB RSS，exit=0；旧last vs 新best版本配对仍仅原3张切片，见`tesla_checkpoint_version_comparison.json`；GPU峰值显存不适用。
- **安装方式**：与TESLA卡相同，附scikit-image计算SSIM。
- **权重需求**：与FLAIR实验共用407.1MB公开checkpoint。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：官方HDF5按index轻量抽取为NPZ；推理只读取`data_B_41`，配对质量评估另读取`data_B_HR`与原生4×LR `data_B_4fold`。
- **图像维度与通道**：本地同split评测20张单通道切片；LR/HR插值平面为128×256，原生4×LR为32×256，逐片推理。
- **尺寸与空间元数据要求**：官方1.2mm、2.4mm、4.8mm命名测试包，无独立切片affine。原始尺寸输出。
- **空间元数据边界**：NPZ测试包只有离散像素/切片和名义分辨率标签，不提供患者RAS/LPS、origin或affine；模型不负责恢复这些物理头信息。输出维持原数组尺寸，但不得据此宣称患者物理空间头被保留。
- **是否自带预处理**：已由官方测试数据预处理；运行时不额外归一化或改变尺寸。
- **其他必需入参**：模型内部输出两阶段progressive结果及最终TESLA结果；同输入比较建议同时保留双三次插值baseline。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：comparison.npz及JSON。
- **字段/数值物理含义**：归一化MR强度。RMSE与标准scikit-image SSIM（data_range=1）按全平面计算。
- **本地实测真实输出样例**：早期三张切片逐例原始片段如下；扩展20张的按阶段均值、逐片优胜计数和资源记录见`20-slice质量汇总`与`20-slice真实推理JSON`。新版20张RMSE/SSIM均值：LR `0.048718/0.856132`，progressive `0.025623/0.946411`，final `0.026060/0.944394`；progressive在RMSE和SSIM上均20/20胜final，final较输入均20/20改善。该组是同一官方test HDF5的20张切片，切片不等于独立受试者。
```json
{
  "input": "samples\\focused\\tesla_official_pairs.npz",
  "validation_level": "three original paired test slices from official IXI HDF5; no claim of independent cases or 3D spatial validity",
  "shape": [
    3,
    1,
    128,
    256
  ],
  "range": [
    -0.022041810676455498,
    0.8332126140594482
  ],
  "scores": {
    "input": [
      {
        "rmse": 0.0485302098095417,
        "ssim": 0.8488454957940295
      },
      {
        "rmse": 0.04930577799677849,
        "ssim": 0.8446517174748979
      },
      {
        "rmse": 0.05009617283940315,
        "ssim": 0.8430905557842467
      }
    ],
    "progressive": [
      {
        "rmse": 0.02883727289736271,
        "ssim": 0.9340456158071451
      },
      {
        "rmse": 0.028356431052088737,
        "ssim": 0.9345144926178895
      },
      {
        "rmse": 0.028631461784243584,
        "ssim": 0.9329315624542412
      }
    ],
    "tesla": [
      {
        "rmse": 0.02892187424004078,
        "ssim": 0.9333706975883544
      },
      {
        "rmse": 0.028400031849741936,
        "ssim": 0.9338760892083319
      },
      {
        "rmse": 0.028803136199712753,
        "ssim": 0.9320938265895258
      }
    ]
  },
  "loaded": [
    {
      "prefix": "prog_4to2",
      "keys": 96
    },
    {
      "prefix": "prog_2to1",
      "keys": 96
    },
    {
      "prefix": "gen_b",
      "keys": 96
    }
  ],
  "file": "comparison.npz"
}
```
- **实测结论与限制**：主比较已扩展为官方test HDF5中20个分散index；旧last vs epoch99版本新旧对照仅3张。官方导出没有患者ID，这些切片不视为20名独立受试者；没有患者空间affine、3D层间连续性或病灶真值。20张上progressive阶段比final refinement有一致的像素保真指标优势，但该结果不能证明临床效用或模型推广性能。


#### 跨域I/O质量追加（HCP 4切片，epoch99权重）
- **输入规格**：HCP官方test HDF5 index 0/333/666/999；HR `[4,1,320,320]`、原生4×LR `[4,1,320,80]`，薄轴是末空间维；模型按官方数据数组的归一化强度输入，不存在affine/RAS/LPS头信息。
- **空间/I-O边界**：原始HCP存储方向上采样到 `[320,320]` 后运行；另做将空间轴转置以把薄轴移至首空间维的独立敏感性探针，不能假定此转置就是官方推荐预处理。输出为同网格归一化MR数组，未恢复物理头。
- **真实质量结果**：原始方向 progressive/final RMSE为`.054665/.054800`、SSIM为`.827590/.835465`，均劣于bicubic `.039772/.904396`；转置探针后progressive/final RMSE `.038680/.038605`、SSIM `.891686/.906248`，仅混合改善，不能支持跨域推荐。样本只有4个无subject ID切片。
- **部署实测**：两次单独CPU推理各约302秒、峰值树RSS约1.27GiB；权重407.1MB。完整逐切片I/O、值域、哈希、限制见`results/focused/tesla_hcp_external_4case_quality.json`。

### <a id="sitk_bspline_baseline"></a>

SimpleITK B-spline（厚层图像插值 · 基线）
- **仓库/文档链接 & 最新版本**：[SimpleITK](https://simpleitk.org/)，2.5系列；经典维护库。
- **调用方式**：Python API `Resample(..., sitkBSpline)`；`restore.py bspline`。
- **部署与资源实测**：pip wheel，无权重；0.419s/71.3MiB CPU。
- **安装方式**：`pip install SimpleITK==2.5.8`；本机Windows wheel，无编译和权重。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：SimpleITK支持NIfTI、MHA/MHD、NRRD、DICOM reader等；wrapper NIfTI。
- **图像维度与通道**：3D单通道。
- **尺寸与空间元数据要求**：需方向、origin、spacing；目标spacing参数。本例1×1×3→1mm。
- **是否自带预处理**：否，目标spacing和插值由调用方指定；不做强度归一化。
- **其他必需入参**：目标spacing。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：NIfTI浮点。
- **字段/数值物理含义**：插值后的图像值；结构不新增、原物理强度近似保留，因边界外插可出现轻微范围差异。
- **头信息行为**：SimpleITK `Resample`输出使用调用方指定的目标spacing，同时沿用参考图像的origin和direction；本wrapper写NIfTI并保留对应方向/原点，尺寸随目标spacing改变。实际输出shape/spacing已记录于样本输出JSON；调用方需检查目标size与覆盖范围。
- **本地实测真实输出样例**：64×64×64，spacing 1mm，范围`[-1.8766,197.4917]`；0.42s。

### <a id="dipy_nlm"></a>

DIPY NLM（MRI去噪 · 低内存研究对照，当前参数不推荐）
- **仓库/文档链接 & 最新版本**：[DIPY denoise](https://docs.dipy.org/stable/reference/dipy.denoise.html)，持续维护。
- **调用方式**：`dipy.denoise.nlmeans(data,sigma,mask=...,rician=True)`；`restore.py dipy_nlm`。
- **部署与资源实测**：pip/NumPy/SciPy依赖；无权重；phantom 0.475s/53.6MiB；IXI 96×96×64三病例、两档噪声约1.9s/102MiB每病例 CPU。
- **安装方式**：`pip install dipy==1.12.1`；本机Windows wheel可安装，依赖NumPy/SciPy/NiBabel；无权重。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：adapter读取NIfTI。
- **图像维度与通道**：3D单通道MRI。
- **尺寸与空间元数据要求**：任意3D数组；输出由wrapper复制affine/header；推荐给mask与噪声sigma。
- **物理邻域注意**：DIPY函数按数组索引邻域（patch/block半径）计算，不按毫米距离重采样；spacing可随数组携带但不会自动做各向同性校正。厚层/各向异性影像应由调用方评估物理邻域或先重采样。
- **是否自带预处理**：否；mask、sigma、Rician/Gaussian模型由调用方设定；无重采样/归一化。
- **其他必需入参**：sigma=6、patch radius=1、block radius=2、Rician=true（本测）。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：NIfTI浮点。
- **字段/数值物理含义**：原MRI相对信号强度；不是HU。
- **本地实测真实输出样例**：grid保持。phantom mask内RMSE `5.9890→3.9370`；IXI同病例模拟Rician σ=12 前景RMSE `11.928→10.289`，但一体素边界带RMSE `11.749→13.248`；σ=6时前景RMSE `6.006→9.543`。低噪声/边缘敏感任务不应默认滤波，四病例均值σ=6前景/边界RMSE `6.009/5.970→9.959/13.957`、σ=12 `11.950/11.772→10.656/14.516`；跨病例评估见质量审计。

### <a id="ants_nlm"></a>

ANTsPy NLM（MRI去噪 · 研究对照，当前参数未通过）
- **仓库/文档链接 & 最新版本**：[ANTsPy](https://github.com/ANTsX/ANTsPy)，持续维护。
- **调用方式**：`ants.denoise_image(image,mask=...,p=1,r=2,noise_model="Rician")`；`restore.py ants_nlm`。
- **部署与资源实测**：pip隔离环境/二进制包；无权重；phantom 4.941s/237.5MiB；IXI 96×96×64三病例、两档噪声约10.5s/265MiB每病例 CPU。
- **安装方式**：`pip install antspyx==0.6.3`；安装二进制包较大，独立环境；无权重。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：adapter使用NIfTI。
- **图像维度与通道**：3D标量MRI。
- **尺寸与空间元数据要求**：ANTs image方向/origin/spacing应正确；本例48×48×40，各向异性1.1×1.3×2mm。
- **是否自带预处理**：部分自带算法内部处理；mask与噪声模式/sigma由调用者判断。
- **其他必需入参**：Rician，p=1,r=2。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：NIfTI浮点。
- **字段/数值物理含义**：相对MRI信号值；非HU。
- **本地实测真实输出样例**：RMSE `5.9890→3.6547`，phantom RSS约235MiB；IXI同病例模拟Rician σ=12 前景RMSE `11.928→8.853`、边界带RMSE `11.749→11.134`；σ=6时前景RMSE `6.006→7.347`。保持输入grid，低噪声时误差反增；四病例均值σ=6前景/边界RMSE `6.009/5.970→7.495/10.477`、σ=12 `11.950/11.772→9.040/11.918`；跨病例评估见质量审计。

### <a id="filter2noise"></a>

Filter2Noise（CT去噪 · 不推荐部署）
- **仓库/文档链接 & 最新版本**：[官方仓库](https://github.com/sypsyp97/Filter2Noise)，本地固定commit `8a30f2730ffc6aa2280f30b73f2417003d7d41dd`（2026-10-10）；[JMI 2026论文](https://doi.org/10.1117/1.JMI.13.2.024004)，arXiv v2于2026-02-18更新。
- **调用方式**：官方主流程是 `DenoisingPipeline(num_stages=2, patch_size=8)` + `LossFunction` + optimizer循环；本地包装命令 `python scripts/focused/runner.py filter2noise_mayo_L506_0081 filter2noise_cpu --input ldct.IMA --reference ndct.IMA --epochs 500 --stages 2 --lambda-edge 400`。
- **部署与资源实测**：权重需求“无权重”，3638个参数；每张图都新初始化并自监督优化500轮。官方toy 512²：207.0秒/1221.9MiB；Mayo 512²五层训练优化194.2–208.2秒/层；有资源采样的三层RSS 1217.7–1221.9MiB，新增两次未采样RSS；CPU 2线程。此耗时是逐图优化+输出，不是权重预热后的单次前向延迟。
- **安装方式**：独立复用CPU环境，实际安装`loguru==0.7.3`；核心依赖Torch、NumPy、scikit-image、Matplotlib。仓库全量requirements还列Gradio/xlstm用于UI和实验变体，非核心主模型推理所需。仓库许可CC BY-NC 4.0，不能按商业可部署依赖纳入。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：官方demo支持`.npy`和`.dcm/.ima`，但核心模型API接收NumPy/Torch张量；本地包装还读入DICOM。
- **图像维度与通道**：2D单通道灰度；本地同一512×512 CT切片逐张训练。
- **尺寸与空间元数据要求**：patch size 8，H/W须能被8整除；官方网络不携带患者空间模型。DICOM像素矩阵、PixelSpacing和位置由调用方保存，本地对NDCT/LDCT核对Rows、Columns、PixelSpacing、ImagePositionPatient、ImageOrientationPatient相同。
- **是否自带预处理**：部分自带；demo以单张输入min-max归一化到[0,1]，但其DICOM分支直接读取`pixel_array`，未应用RescaleSlope/Intercept。本地wrapper先按DICOM slope/intercept转HU，再按LDCT该层min/max映射到[0,1]，输出逆映射回HU；这是为了保留物理数值的适配，而不是上游标准的DICOM完整I/O。
- **其他必需入参**：每图epochs、学习率、λ、阶段数；本测epochs=500、lr=0.001、λ=400、2 stages。每个切片独立优化，体数据没有层间上下文。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：NumPy `.npy` 浮点数组；包装器另输出JSON指标与sigma-map摘要。没有DICOM/NIfTI空间头自动写出。
- **空间头/强度边界**：输出数组只有像素矩阵；DICOM/NIfTI的affine、spacing、方向、origin不随`.npy`保存，需调用方从来源影像显式关联/写回；本地adapter依据输入DICOM slope/intercept将结果逆变换回HU，但算法本身输出不携带HU元数据。
- **字段/数值物理含义**：2D滤波结果回映射到输入来源HU范围；同矩阵尺寸，无患者坐标变换。sigma maps为模型逐像素预测的空间/范围滤波参数，不是置信度。
- **本地实测真实输出样例**：官方随仓库512² clean/noisy sample：PSNR34.984→38.796dB、SSIM0.821→0.907。真实AAPM Mayo L506 same-patient QD/FD五层：Filter2Noise whole RMSE均值35.142HU，低于input36.079但高于BM3D24.841、NLM26.710、RDDM21.048；所有评估区域0/5胜任一基线。逐层及汇总结果。

### <a id="yado_ren2n"></a>

YADO ReN2N（结构脑MRI去噪 · 高资源研究备选）
- **仓库/文档链接 & 最新版本**：[YADO ECCV 2026官方仓库](https://github.com/Deep-MI/YADO)；公开OASIS T1 1.0mm un-guided ReN2N checkpoint，单档ZIP约1.49GB，模型及权重许可以官方记录为准。
- **调用方式**：独立环境运行 `python scripts/focused/runner.py yado_cpu_infer yado_cpu_infer --run weights/focused/yado/oasis_t1w_1p0_u-ReN2N --config weights/focused/yado/cpu_lowmem_override.yml --input noisy.nii.gz --mask mask.nii.gz`；实现见`yado_cpu_infer.py`，CPU/map_location/batch=1薄适配官方NIfTI wrapper。
- **部署与资源实测**：单checkpoint压缩文件1.49GB；Torch 2.2.0+cpu、MONAI1.3.0、MONAI Generative0.2.3隔离环境；四个96×96×64样本平均314.15秒/例，进程树RSS峰值2.74–2.80GiB，2线程CPU。无GPU。
- **安装方式**：独立`envs/yado_cpu`；需要Torch/MONAI/MONAI Generative及官方源码和权重，不能视作纯pip一行安装；作者Docker约12.4GB。本机权重下载做MD5、ZIP CRC与checkpoint SHA256校验。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：NIfTI `.nii.gz`；官方wrapper也通过NIfTI图像及可选mask工作。
- **图像维度与通道**：3D结构脑MRI，单通道T1；选用checkpoint为1.0mm un-guided T1，不可泛化为任意部位/序列。
- **尺寸与空间元数据要求**：测试输入96×96×64、1mm RAS；官方内部conform至SPL/模型方向，并根据mask/模型配置裁切；不是任意厚层扫描的无损直通处理。
- **空间头信息边界**：所选checkpoint和本地测试输入为1mm各向同性；本地输出经方向还原后shape与affine匹配该输入。该实测不证明其他spacing/覆盖范围输入都能无损保留头信息，厚层数据会经过conform/resampling，需逐例核对网格。
- **是否自带预处理**：部分自带；自动执行robust强度映射至[0,255.999]后转uint8、空间conform和模型推理。强度剪裁/量化会丢信息；mask需调用方提供并与影像同网格。
- **其他必需入参**：对应模型run目录、config、脑mask和正确的序列/分辨率配置；本地CPU适配将推理batch固定为1。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：NIfTI `.nii.gz` uint8；日志及资源JSON另存。需用`nibabel.as_closest_canonical`从输出SPL方向回到RAS供配对评价。
- **字段/数值物理含义**：输出是去噪后的MRI相对信号uint8，不是HU，也不保留输入连续强度的无损物理标定；raw轴顺序64×96×96，重定向后为96×96×64，canonical affine与本例输入精确一致。
- **本地实测真实输出样例**：sub-012..015四例合成Rician sigma12，mask RMSE宏平均输入11.950→YADO6.671，BM3D7.255、2D NLM8.682；YADO 4/4胜BM3D，2-voxel边界RMSE均值8.061。低噪声sigma6同四例mask RMSE YADO5.063、BM3D4.449、NLM5.244；YADO 0/4胜BM3D，边界宏平均6.112高于输入5.992。原始结果与几何见sigma12四例summary和sigma6 summary；不代表真实重复采集或临床病灶保真验证。

### <a id="fondue_lt"></a>

FONDUE_LT（解剖MRI去噪 · 研究候选）
- **仓库/文档链接 & 最新版本**：[GitHub](https://github.com/waadgo/FONDUE)，固定提交`b585fa0e17b9bfa524a2622e5fe0f49e16434dac`（2026-10-16，修复SimpleITK输入切片构造，权重与CLI未变）；[Zenodo权重](https://zenodo.org/records/11403900) v1.2（2024-04-14，CC BY 4.0）。代码仓库无LICENSE。
- **调用方式**：官方`python fondue_eval_simpleitk.py --in_name input.nii.gz --keep_dims True --intensity_range_mode 2 --no_cuda`；原研究工程入口`python scripts/focused/runner.py fondue_ixi_sub012_sigma12 fondue_ixi_cpu`。
- **部署与资源实测**：权重`FONDUE_LT.pt` 37.09 MB；96×96×64体积，CPU 2线程、batch 1，65.4–68.5 s/例，峰值RSS 620–623 MiB；无GPU。
- **安装方式**：上游README锁定Python 3.9/PyTorch 1.13.1；本机PyTorch 2.12需安全加载兼容wrapper（allowlist `getattr`/`OneCycleLR`），其余调用上游预处理与网络。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：`.nii`、`.nii.gz`、`.mnc`。
- **图像维度与通道**：3D单通道解剖MRI，优先T1w。
- **尺寸与空间元数据要求**：支持多分辨率，建议近等体素；`keep_dims=True`时保持输入网格。
- **是否自带预处理**：部分自带。robust rescale与逐体min-max归一化到[0,1]，三正交方向预测融合，推理后按`intensity_range_mode=2`映回输入范围。
- **其他必需入参**：权重路径、`--keep_dims`、`--intensity_range_mode`、`--no_cuda`。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：3D浮点`.nii/.nii.gz/.mnc`，无JSON。
- **字段/数值物理含义**：去噪后的MRI相对强度，不是HU；8/8次实测保持原网格。
- **本地实测真实输出样例**：IXI sub-012..015合成Rician噪声，四例等权：

| 噪声 | 方法 | 全mask RMSE | 边界RMSE | 内部RMSE |
|---|---|---:|---:|---:|
| σ=6 | 输入 / FONDUE_LT / YADO / BM3D | 6.009 / 5.321 / 5.063 / 4.449 | 5.992 / 6.697 / 6.112 / 4.924 | 6.015 / 4.695 / 4.603 / 4.257 |
| σ=12 | 输入 / FONDUE_LT / YADO / BM3D | 11.950 / 7.032 / 6.671 / 7.255 | 11.859 / 8.990 / 8.061 / 8.425 | 11.984 / 6.130 / 6.064 / 6.762 |

### <a id="sitk_n4"></a>

SimpleITK N4（MRI偏置场 · 主力）
- **仓库/文档链接 & 最新版本**：[SimpleITK N4 API](https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1N4BiasFieldCorrectionImageFilter.html)，当前2.5系列。
- **调用方式**：`N4BiasFieldCorrectionImageFilter.Execute(image,mask)`；`restore.py sitk_n4`。
- **部署与资源实测**：pip wheel，无权重；最新四强度同输入sweep算法累计2.184s（外部进程2.707s；0.546s/例）、采样峰值RSS86.6MiB（体模）；另在IXI真实解剖+合成场4×3条件复测为17.55s/体、95.9MiB。
- **安装方式**：`pip install SimpleITK==2.5.8`；无额外权重，Windows wheel。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：SimpleITK Image，wrapper NIfTI。
- **图像维度与通道**：3D MRI标量图及UInt8前景mask。
- **尺寸与空间元数据要求**：影像与mask必须同shape及物理网格；本例48×48×40、1.1×1.3×2mm。
- **是否自带预处理**：部分自带N4估场；mask生成、参数和输入强度准备由调用方完成。
- **其他必需入参**：同网格mask，迭代[30,20]。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：NIfTI浮点校正图。
- **字段/数值物理含义**：校正相对强度值；不会把MRI变成HU；沿用输入grid。
- **本地实测真实输出样例**：四档解析乘性偏置场s=`0.25/0.5/1.0/1.5`，mask内经单一全局比例拟合的RMSE `5.229→0.184 / 10.411→0.295 / 20.462→1.150 / 29.851→13.421`；第4档残余外层组织CV仍0.1422。另在IXI四例注入s=0.5/1场后gain-fit RMSE均值19.112→10.669、37.189→23.790（4/4改善），原始RMSE 19.567→14.621、40.800→25.377，grid全保留；零注入控制中两实现都会偏离原始输入，4例均未降低gain-fit误差，说明不可无条件调用。输出same_grid=true。比例拟合使用评估真值像素，仅是描述性指标。详见跨病例复测。

### <a id="ants_n4"></a>

ANTsPy N4（MRI偏置场 · 备选）
- **仓库/文档链接 & 最新版本**：[ANTsPy](https://github.com/ANTsX/ANTsPy)，持续维护。
- **调用方式**：`ants.n4_bias_field_correction(image,mask=...)`；`restore.py ants_n4`。
- **部署与资源实测**：pip ANTsPy；无权重；最新四强度同输入sweep算法累计1.345s（外部进程2.858s；0.336s/例）、采样峰值RSS239.7MiB（体模）；另在IXI真实解剖+合成场4×3条件复测为25.33s/体、248.6MiB。
- **安装方式**：`pip install antspyx==0.6.3`；与DIPY/SimpleITK隔离无关，可单独维护；无权重。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：ANTs image，wrapper NIfTI。
- **图像维度与通道**：3D单通道MRI及mask。
- **尺寸与空间元数据要求**：mask/image物理网格对应。
- **是否自带预处理**：部分自带；强度/背景mask及迭代由调用方负责。
- **其他必需入参**：mask；本测shrink=1、迭代[30,20]。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：NIfTI浮点。
- **字段/数值物理含义**：bias-corrected MRI强度，保留输入方向和spacing，不是HU。
- **本地实测真实输出样例**：与SimpleITK使用同一解析乘性场四档，gain-fit RMSE `5.229→0.205 / 10.411→0.325 / 20.462→1.124 / 29.851→13.421`；中强场两方法结果接近，强场残余CV仍高。IXI四例三条件复测中，正场时ANTsPy与SimpleITK gain-fit几乎相同；零场时两者都会明显改变输入。ANTsPy用时25.33s/体、248.6MiB，高于SimpleITK的17.55s和95.9MiB。Same_grid=true；比例拟合指标仅为参考数据描述性对照。

### <a id="sitk_diffusion"></a>

SimpleITK曲率各向异性扩散（CT去噪 · 低资源研究对照，当前参数增益有限）
- **仓库/文档链接 & 最新版本**：[SimpleITK](https://simpleitk.org/)，2.5系列。
- **调用方式**：`CurvatureAnisotropicDiffusion(image, timeStep, conductanceParameter, numberOfIterations)`；`restore.py sitk_diffusion`。
- **部署与资源实测**：无权重；12个LIDC CT ROI平均0.914s/例、最高110.5MiB RSS CPU。
- **安装方式**：`pip install SimpleITK==2.5.8`；无需权重/编译。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：SimpleITK Image，wrapper NIfTI。
- **图像维度与通道**：3D scalar CT。
- **尺寸与空间元数据要求**：spacing和轴向正确；时间步须满足算法稳定条件；不改变spacing。
- **是否自带预处理**：否，窗宽、参数和临床噪声结构由调用方处理。
- **其他必需入参**：本测时间步0.03125、conductance=3、迭代5。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：NIfTI浮点CT。
- **字段/数值物理含义**：算法输出灰度近似HU，范围可漂移；同网格，需逐例检查边缘与HU。
- **本地实测真实输出样例**：same_grid=true；+100HU小ROI MAE `20.510→19.763HU`，提升有限。在12例真实结节ROI叠加Gaussian噪声的同源参考测试中，当前固定设置的结节RMSE宏均值σ10/25分别为10.145→41.235HU、24.337→44.166HU，12/12例均未改善；2mm边界同样未改善。只否定当前conductance=3配置，不代表算法经调参后的上限。

### <a id="rddm_balanced"></a>

RDDM-Balanced（LDCT去噪 · 同域单患者526层质量已验证/高内存研究候选）
- **仓库/文档链接 & 最新版本**：[官方仓库](https://github.com/Jayx-Wang/RDDM)、[PyPI项目/0.1.2发布](https://pypi.org/project/rddm/)、[项目说明](https://wang-axis.github.io/open-codes/rddm/)；核验时PyPI最新为`rddm==0.1.2`（2026-05-28，44.1kB universal wheel，PyPI Trusted Publishing provenance指向官方GitHub）；GitHub main最新提交为2026-05-28（`ca5dc920`，版本升级），仓库记录16次提交、8 stars/1 fork、0 watchers；PyPI最新`0.1.2`同日发布且带Trusted Publishing provenance，但GitHub Releases最新tag仍为`v0.1.1`（5月24日），`0.1.2`没有对应release tag。代码仓库LICENSE为MIT，官方项目页一致；PyPI license字段为空但包含`LICENSE`文件。Google Drive预训练权重链接未单独声明权重再分发/商用许可，不可用代码MIT替代确认权重权利。至2026-12-03无5月28日之后的上游提交，且公开采用证据仍弱。
- **调用方式**：官方`rddm-infer-single --ldct_path scan.IMA --checkpoint rddm_balanced_050000.pth --hu_min -1024 --hu_max 3072 --use_fp16 false --out_dir out`；本地NIfTI适配器为`model(eps, x_prime=x)`，单次随机噪声前向。
- **上游许可/采用复核**：代码MIT不自动授予checkpoint再分发/商用权；PyPI 0.1.2未对应GitHub release tag（最新tag v0.1.1），仓库8 stars/1 fork、近6个月无新commit；详见核验JSON。
- **部署与资源实测**：`pip install rddm==0.1.2`（本机CPU torch `2.12.0+cpu`；权重不随pip包安装）；balanced权重437,734,182 bytes、SHA-256 `2159638e0ba9181988a01ef910347a8378f541613ecdef2044269bde9d0b72bd`；11×2个512×512 LIDC切片CPU前向均值0.990s/切片，进程峰值RSS 1,832.7MiB；新增11例×2噪声×3随机seed同噪声crop ROI对照79.228s / 1769.6MiB；AAPM Mayo L506全526层CPU单切片流式推理544.99s、1.009s/层、采样峰值RSS 2,089.8MiB；官方单层DICOM CLI端到端3.927s、峰值RSS 3,556.2MiB。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：官方单张DICOM `.IMA/.dcm`；官方CLI不是3D NIfTI reader。本地测评adapter读取NIfTI并逐层调用网络。
- **图像维度与通道**：二维512×512单通道CT；网络另接同形状随机噪声通道，非整卷3D推理。
- **尺寸与空间元数据要求**：模型配置image_size=512；官方DICOM输入取一张切片。AAPM Mayo L506配对序列为512×512、像素间距0.7421875mm、层厚1mm、切片中心间距0.8mm；官方输出不携带完整volume affine。本地NIfTI单层adapter显式保留该slice affine；本轮批处理NPY本身不含空间头，空间信息需从配套DICOM/JSON重建。
- **是否自带预处理**：部分自带；DICOM slope/intercept换HU，clip到`[-1024,3072]`并线性映射`[-1,1]`；没有三维重采样/跨层一致性处理。
- **其他必需入参**：checkpoint、HU上下界；单步随机噪声和种子决定可复现输出；输入需和训练域相符（作者训练设置Mayo quarter-dose、B30、1mm）。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：官方CLI保存窗宽窗位处理TIFF和info文本；本地NIfTI适配器写float32 `512×512×1 .nii.gz`；全序列验证器另写float32 HU的`526×512×512 .npy`及JSON指标；同输入配对ROI验证器写裁回原96×96层面的float32`.nii.gz`及含3个随机seed的JSON逐例指标。
- **字段/数值物理含义**：输入归一化之外的值会被clamp，输出HU有界于`[-1024,3072]`；窗口TIFF不可用于定量HU比较。LIDC数据存在−2048HU FOV填充值时必须传有效视野mask并恢复padding。
- **本地实测真实输出样例**：LIDC既有完整切片测试：σ25结节RMSE `24.135→18.138HU`（11/11改善）、σ10结节`9.740→9.534HU`（8/11）。新增和BM4D/BM3D共享同一结节ROI噪声块、RDDM全幅512切片推理的11例审计：σ10结节RMSE RDDM/BM4D/BM3D=`9.625/8.683/8.928HU`，RDDM只在4/11例胜BM4D；σ25=`17.274/15.620/16.697HU`，RDDM只在1/11胜BM4D，三seed内RMSE SD均值0.036/0.054HU。三种输出均保持reference结节/壳层对比度符号11/11例；RDDM平均绝对对比度偏差σ10/25为1.70/3.44HU，略高于BM4D 0.79/3.33及BM3D 0.78/3.07HU。RDDM该任务CPU三次墙钟77.016–79.228s、RSS1769.6–1789.0MiB，输入crop外上下文加固定seed噪声；source CT仍含噪且iid噪声非LDCT模型。另在AAPM Mayo L506配对526层：平均逐层MAE/RMSE/PSNR/SSIM=`13.844HU / 19.039HU / 46.787dB / 0.98079`，体内阈值RMSE `22.942HU`；同输入BM3D sigma60全图RMSE `21.759HU`、NLM sigma60 `24.210HU`、identity `31.981HU`，RDDM逐层RMSE优于这些基线526/526层。QD为投影模拟剂量，以上属单患者/有限合成实验，不代表临床泛化或病灶保真。
- **旧版同患者探索性基线（参数曾参考L506第81层，不作为主要优劣结论）**：AAPM公开Mayo L506的FD/QD完整526层均配对；InstanceNumber 81与官方仓库样例逐字节一致。RDDM seed0逐层均值MAE/RMSE/PSNR/SSIM=`13.844 HU / 19.039 HU / 46.787 dB / 0.98079`；阈值体内(`NDCT>-950 HU`)RMSE=`22.942 HU`。同输入旧设置全图RMSE：identity `31.981 HU`、NLM sigma25/60 `26.355/24.210 HU`、BM3D sigma60 `21.759 HU`（old L506 slice81 parameter selection; exploratory only）。剔除用于固定经典参数的层81后，525层RDDM/BM3D60/NLM60/NLM25 RMSE为`19.020/21.726/24.186/26.313 HU`；排除该层不能消除在同一患者选择参数带来的偏倚。Seed1/seed0逐层均值差0.000003HU，输出像素差MAE/RMSE=`0.324/0.475 HU`、最大12.814HU。BM3D许可限非商业；无泄漏的参数锁定对照见下方新审计。LIDC 11例扩至sampling seed0/1/2：σ10病灶RMSE均值9.534/9.531/9.533 HU（各8/11改善），2mm边界9.636/9.635/9.620 HU（6/11、6/11、7/11改善）；σ25病灶18.138/18.124/18.172、边界18.499/18.503/18.550 HU（三seed均11/11改善）。病例内三seed RMSE标准差均值仅0.032–0.043 HU，但像素并不完全复现：病灶最大seed差4.79HU，故复跑必须固定seed。此为合成加噪，不是采集LDCT质量证据。补充边缘代理审计：NDCT体内最高10%面内梯度像素上，RDDM边缘梯度幅值/向量RMSE=26.356/25.937 HU/mm，QD原图34.012/36.438、NLM25为33.902/35.899、NLM60为40.894/39.626；RDDM边缘幅度为参考的0.9899，方向余弦0.9946，幅值RMSE逐层优于三种对照526/526。此为单患者高梯度代理，并非病灶标注保真验证。边缘审计JSON。论文报告的526张测试切片来自单一留出患者L506，仓库说明拆分遵循论文；本地复验完整单患者序列，但不能证明患者间泛化（[论文](https://arxiv.org/abs/2605.17188)，[官方仓库及推理示例](https://github.com/Jayx-Wang/RDDM)）。项目2026年发布且提供公开预训练权重，但截至核验时公开采用规模有限（官方GitHub页面核验时约8 stars/1 fork）；不应以论文或仓库热度代替独立复现。seed0/seed1完整序列质量JSON、seed比较JSON、剔除层81复核JSON、固定参数基线JSON为复核记录。

### <a id="bm3d"></a>

BM3D（逐切片CT去噪 · 科研质量首选/默认部署淘汰）
- **仓库/文档链接 & 最新版本**：[PyPI bm3d](https://pypi.org/project/bm3d/) 4.0.3（2024-09）；当前软件仍提供更新版本，包元数据为Alpha；**许可仅限非商业用途**，若进入商业/生产流程必须另行取得许可。
- **调用方式**：Python `bm3d.bm3d(slice_hu / 100.0, sigma_psd=sigma_hu / 100.0) * 100.0`；本地wrapper逐轴向切片循环，未做跨层滤波。
- **部署与资源实测**：`pip install bm3d==4.0.3`（含bm4d依赖；CPU可运行）；无权重。13个96×96×32病例平均runner墙钟29.048s、最高134.0MiB RSS，CPU；网格/affine保留。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：上游API接收NumPy数组；本地脚本读NIfTI CT (`.nii.gz`)。
- **图像维度与通道**：上游算法单通道2D灰度；本地3D单通道切成32张2D切片，HU除以100作为算法强度尺度。
- **尺寸与空间元数据要求**：单张切片尺寸可变；SimpleITK/NIfTI读取侧按原96×96×32和各向异性spacing运行，不要求统一到各向同性。
- **是否自带预处理**：否；wrapper负责固定尺度缩放，调用方需选noise sigma并确定尺度，切片算法不建模层间关联。
- **其他必需入参**：`sigma_psd`；本地σ=10/25 HU，比例缩放为0.1/0.25。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：Python NumPy float32数组，wrapper写NIfTI浮点图像。
- **字段/数值物理含义**：重建HU近似原单位；13例同源合成噪声下σ10/25HU结节与2mm边界RMSE均13/13改善；synthetic iid Gaussian，不代表真实LDCT。
- **本地实测真实输出样例**：13例同输入σ10/25HU结节RMSE均值 `10.128→8.717 HU` / `24.425→16.822 HU`；两档核心与2mm边界RMSE均13/13改善；对比度均值变化−0.024%/−0.063%（BM4D结节-0–6mm壳层对比变化−0.028%/−0.075%），同网格。仅为合成iid Gaussian实验，源CT本身含采集噪声。

### <a id="bm4d"></a>

BM4D（3D CT去噪 · 研究性补充对照，不进入默认部署）
- **仓库/文档链接 & 最新版本**：[官方BM3D/BM4D页面](https://webpages.tuni.fi/foi/GCF-BM3D/) / [PyPI bm4d](https://pypi.org/project/bm4d/)；截至2026-12核验PyPI最新仍为4.2.5（Python包2024-09-06发布；官方页面另列2025-03 MATLAB包更新）。这是成熟经典算法包，不是近两年新一代模型。官方许可限非营利教育与科研用途。
- **调用方式**：`bm4d.bm4d(volume_hu / 100.0, sigma_psd=1.0, profile="np") * 100.0`；本地脚本逐3D ROI处理。
- **部署与资源实测**：`pip install bm4d==4.2.5`；CPU，无权重；Mayo 32×128×128体积全复跑中算法4.41–6.52秒/段，八段总runner墙钟204.97秒、峰RSS658.2MiB；另13个96×96×32 LIDC crop配对任务峰RSS 381.0MiB，runner平均墙钟18.018秒/例（新增case13为11.566秒；CPU）。该二进制包有非商业许可限制，不适合未经授权纳入商业部署。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：BM4D API接收NumPy体数据；Mayo配对wrapper输入DICOM目录和RDDM参考`.npy`，另有LIDC质量验证wrapper读取`.nii.gz`。
- **图像维度与通道**：单通道3D灰度，数组顺序`[z,y,x]`；Mayo使用32×128×128 HU体块，LIDC验证使用96×96×32 NIfTI crop。
- **尺寸与空间元数据要求**：未要求固定尺寸，但建议使用物理间距近似一致体素；BM4D本体只读数组，不读取DICOM/NIfTI affine。调用端负责配对、方向、spacing与空间头维护。
- **是否自带预处理**：部分自带（协同滤波）；不做DICOM读写、重采样、窗宽窗位或HU转换。本地按HU/100缩放，参数sigma=100HU；真实噪声通常非平稳/非高斯，需谨慎解释。
- **其他必需入参**：`sigma_psd`和profile；wrapper用`--sigma-hu`指定BM4D噪声强度，`--bm3d-sigma-hu`独立控制2D比较基线（默认100HU），避免参数敏感性比较时两者同时变化；本地采用`profile="np"`完整实现。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：BM4D API返回NumPy数组；Mayo wrapper保存数组及指标JSON，LIDC wrapper将预测写为float32`.nii.gz`并将分区质量写入`quality.json`。
- **字段/数值物理含义**：本地按`*100`映回HU，输出保持输入数组形状；LIDC NIfTI wrapper沿用源affine/header并复核same-grid，Mayo数组wrapper的DICOM几何由外部manifest保存。
- **本地实测真实输出样例**：L506 held-out病例8个32×128×128空间slab病例等权软组织RMSE `51.697 (QD)→29.336 (BM4D) HU`，BM3D `31.663`、RDDM `29.865 HU`；body均值BM4D `31.910`、RDDM `31.339 HU`。BM4D对2D BM3D两区域均8/8 slab胜；相对RDDM软组织7/8胜、body 3/8胜。此前新增的头端0–32层中RDDM两区域均优于BM4D，提示空间位置敏感。另13个LIDC正结节crop的受控iid噪声配对结果及HU边界代理见质量审计；L506的八段全来自一患者、参考CT仍含噪、无病灶/读片真值，不推出临床优势。

### <a id="skimage_nlm"></a>

scikit-image NLM（逐切片CT去噪 · 低资源条件性备选）
- **仓库/文档链接 & 最新版本**：[scikit-image restoration API](https://scikit-image.org/docs/stable/api/skimage.restoration.html) / [PyPI](https://pypi.org/project/scikit-image/)，本机`scikit-image==0.26.0`；BSD许可生态。
- **调用方式**：`denoise_nl_means(slice, h=0.8*sigma_hu, sigma=sigma_hu, patch_size=3, patch_distance=2, fast_mode=True, preserve_range=True)`。
- **部署与资源实测**：CPU、无权重；13个96×96×32病例平均`0.810s/例`、最高`86.3MiB RSS`，输出同grid。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：NumPy数组；本地wrapper读取`.nii.gz`。
- **图像维度与通道**：本地逐张2D单通道切片；保持HU量级浮点数据。
- **尺寸与空间元数据要求**：可变2D尺寸；不改NIfTI的spacing/affine。
- **是否自带预处理**：不自动做DICOM窗宽窗位；本地按HU估计并传入Gaussian sigma，逐轴切片。
- **其他必需入参**：噪声标准差、patch参数；参数需和真实噪声估计相符。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：NumPy float32，wrapper写浮点NIfTI。
- **字段/数值物理含义**：估计的去噪HU；输出网格、affine与输入一致。
- **本地实测真实输出样例**：13例下σ10结节RMSE `10.128→10.215 HU`（2/13例改善）；σ25 `24.425→23.109 HU`（9/13例改善）。快速但效果依赖噪声幅度；不要无条件处理低噪CT。

### <a id="bm3dornl"></a>

bm3dornl（新近断层伪影滤波 · 未完成适配验证）
- **仓库/文档链接 & 最新版本**：[PyPI bm3dornl](https://pypi.org/project/bm3dornl/) 0.12.1（2026-10-24，MIT），[官方安装文档](https://bm3dornl.readthedocs.io/en/latest/installation.html)，[上游API](https://bm3dornl.readthedocs.io/en/latest/api.html)。
- **调用方式**：官方示例`bm3d_ring_artifact_removal(array, mode="generic", sigma_random=...)`。
- **部署与资源实测**：无权重；要求Python≥3.12，但官方只列Linux x86_64与macOS ARM64。机器有Python 3.12.15，仍是Windows；本地实际执行`pip download --no-deps --only-binary=:all: bm3dornl==0.12.1`返回exit 1、无匹配wheel且未下载；官方支持平台仅Linux x86_64/macOS ARM64。当前也无WSL发行版、Docker、Rust/cargo，源码构建需Pixi/Rust。未安装/未运行算法；详见质量审计中的本机wheel探测。PyPI显示0.12.1近月发布，不能据此当作CT体图去噪工具：设计输入是归一化sinogram。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：NumPy二维/三维数组sinogram；不是DICOM/NIfTI直接模型接口。
- **图像维度与通道**：2D sinogram或3D堆栈。
- **尺寸与空间元数据要求**：要求输入按投影/探测器几何组织；与病人坐标CT volume不可直接等同。
- **病人空间头/HU适用性**：对该sinogram数组接口，患者NIfTI affine、体素spacing、RAS/LPS及CT HU语义均不适用；探测器/投影几何须由采集与重建流程另行提供。本机未能安装运行，实际输出网格和数值范围未测。
- **是否自带预处理**：需调用方完成sinogram构建/归一化和几何约定。
- **其他必需入参**：噪声sigma与generic/streak模式。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：预期返回NumPy数组；本地未运行，不能给出实际输出样例或资源数。
- **字段/数值物理含义**：sinogram伪影抑制结果，而非本次HU体数据去噪输出。
- **本地实测真实输出样例**：未实测；不纳入当前工具推荐。即使未来可运行，也只适用于具备投影几何的sinogram，不可直接处理常规NIfTI体图。

### <a id="totalsynth"></a>

TotalSynth / ImpactSynth（MRI/CBCT→合成CT · 研究候选）
- **仓库/文档链接 & 最新版本**：[SlicerImpactSynth](https://github.com/vboussot/SlicerImpactSynth) / [模型卡](https://huggingface.co/VBoussot/ImpactSynth/blob/7c3823ab48b468ad015a6ffef644b6f06fcdedb3/MR_MODEL_INFO.md)，2026 TotalSynth/ImpactSynth whole-body模型；模型卡HEAD `7c3823ab48b468ad015a6ffef644b6f06fcdedb3`（2026-12-02），本机CLI包1.9.0、应用快照`b8c114de2eb805a620c16c21d6b27a1af70d531e`。当前CV_0文件`CV_0.safetensors` 104,464,084 bytes，SHA-256 `1030249a17bb2cb6fb4bbba5b5102826be4b3c6c8f357daffb52fca8a3cea104`；代码/权重Apache-2.0，数据保留各自许可。
- **调用方式**：CLI `impact-synth-konfai synthesize MR -i input.nii.gz -o out/ --cpu 2 --ensemble 1 --tta 0`；当前权重名指定fold复验：`konfai-apps infer VBoussot/ImpactSynth:MR -i input.nii.gz -o out/ --cpu 2 --ensemble-models CV_0.safetensors --tta 0`。实测显式`safetensors`名与缓存旧别名的1HNC125预测逐体素一致。
- **部署与资源实测**：单fold权重104.46MB；5折共522.32MB。上游推荐5折ensemble、TTA=2；本机当前`impact-synth-konfai==1.9.0`，MR app revision `b8c114de2eb805a620c16c21d6b27a1af70d531e`。CPU CV_0/TTA0全量sub-14为114.837s/2562.1MiB；五折/TTA0缓存全量407.969s/2386.9MiB。首次下载模型后五折运行首次尝试在600s时限、推理94%处中断；权重缓存后完成。完整官方5-fold/TTA=2已在sub-14同病例实测：1106.985s/2448.3MiB；相对5-fold/TTA0的407.969s/2386.9MiB，软组织MAE仅改善0.62HU、body/bone略恶化，且软组织MAE仍远差于常数40HU基线26.26HU。上游24GB GPU单折约24s、系统RAM约2GB为作者参考值，不等于本机实测。
- **安装方式**：`pip install impact-synth-konfai==1.9.0`；随KonfAI引入PyTorch与辅助包，独立环境。CPU需显式`--cpu 2`；首次CLI自动从Hugging Face拉取模型资源，下载时间计入冷启动。
- **跨病种质量边界（2026-12-04）**：同一Zenodo记录脑膜瘤4例和前庭神经鞘瘤3例，软组织MAE的五折等病例均值分别54.82/55.30 HU，CV_0为57.90/58.35 HU；五折在两组7/7病例优于单折，但仍7/7差于各组常数40 HU基线。只能作为该同源队列的研究级负向质量信号；训练患者重叠未核、无病灶/读者/剂量真值。逐例输出见脑膜瘤四例对照和前庭三例对照。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：上游称DICOM、NIfTI、NRRD、MHA。
- **图像维度与通道**：3D单通道MRI（目标是合成CT）或CBCT（选择对应app）；MRI须保留实际采集强度和序列/部位信息。术前CE-T1W头部外部sub-18可推理，但软组织质量测试未通过，不能当成广义脑MRI支持证据。
- **尺寸与空间元数据要求**：本地可处理384×384×376、0.5mm各向同性体积；内部进行重采样/patch并映回输入网格。实际推理须保留正确NIfTI affine、spacing及FOV；不得先裁成小patch后假定结果等同全视野。
- **是否自带预处理**：是，模型应用负责重采样、body mask、强度截断/归一化与patch后处理；要求调用方提供原始MRI强度，不能自行HU映射。MRI对比、部位和放疗采集域可能造成域偏移。
- **其他必需入参**：MR / CBCT app、指定checkpoint/ensemble折数、TTA与CPU/GPU；QA时还需同患者已配准参考CT及可选mask。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：sCT NIfTI/Slicer volume；本机`.nii.gz`实测float32。启用不确定性时额外保留推理栈/不确定性结果。
- **字段/数值物理含义**：输出意图为HU的合成CT，NIfTI保留输入affine和spacing；same-grid不保证患者级配准准确，也不保证各模态 HU 误差合格。需用同患者参考CT分层核验HU。
- **本地实测真实输出样例**：小型I/O NIfTI为64×64×22、1×1×3mm、RAS，HU[-1024,1132]，same_grid=true。SynthRAD两例CV_3开发验证slab输出same-grid，软组织MAE30.50/37.11HU（高于40HU常数25.88/27.31）。Zenodo外部脑血管CE-T1W 0.5mm体积保持输入affine/spacing；本次sub-14 CV_0全区body MAE120.63HU、软组织MAE/RMSE52.35/129.76HU；五折TTA0全区117.63HU、软组织51.79/126.12HU，仍差于常数40HU软组织MAE26.26。五折TTA0输出float32，shape 440×440×376，HU范围[-1024,1581.24]；五折TTA2范围[-1024,1557.10]，同网格。无病灶标注/剂量验证；该外部CE-T1质量未通过，不等于工具在作者放疗域整体失败。详见六例外部汇总、五折实测和TTA配置对比。

### <a id="yoda_t1_flair"></a>

YODA rs_FLAIR_from_T1（T1→FLAIR对比度合成 · 研究候选）
- **仓库/文档链接 & 最新版本**：[GitHub](https://github.com/Deep-MI/YODA)，主干commit `86e8dc82f78d68bfc66f1d66f19ddd7f732d5bfa`（2026-09-01）；[Zenodo v1权重](https://zenodo.org/records/19088324)（2026-03-18，CC BY 4.0）；代码Apache-2.0。
- **调用方式**：`python wrapper.py --run <weights/rs_FLAIR_from_T1> --checkpoint ckpt/last.pth --config <config_cpu.yml> --output <prediction.nii.gz> <registered_T1.nii.gz> --axial_only --crop`。
- **部署与资源实测**：checkpoint 428.3 MB（约408.5 MiB）；CPU推理350.96–360.4 s/例，峰值RSS 2.7–3.3 GiB；无GPU。示例配准预处理67.6 s、约1.03 GiB。
- **安装方式**：CPU PyTorch隔离环境，设备选择与`torch.load(map_location='cpu')`做小适配；官方容器约11.5 GB。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：NIfTI（`.nii.gz`）。
- **图像维度与通道**：3D单通道T1 MRI；示例原始T1为224×320×320、0.8 mm；模型按2.5D切片上下文预测。
- **尺寸与空间元数据要求**：序列需与权重配置一致；多序列任务须先共配准。本次用SimpleITK刚性近似配准，非官方FreeSurfer流程。
- **是否自带预处理**：部分自带。按配置做强度rescale、切片/方向组织与可选裁剪；配准与输出回参考网格由调用方完成。
- **其他必需入参**：权重目录、checkpoint、配置文件；`--axial_only`、`--crop`改变推理路径与覆盖范围。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：`uint8` NIfTI，224³、约1 mm，裁剪后的模型网格。
- **字段/数值物理含义**：conform 0–255域的合成FLAIR灰度，无概率字段；affine与原图完整网格不同，评价前按物理空间重采样。
- **本地实测真实输出样例**（对照基线为配准后的T1输入）：

| 样本 | RMSE 合成/基线 | MAE 合成/基线 | 相关系数 合成/基线 |
|---|---:|---:|---:|
| 官方示例 | 24.687 / 26.232 | 11.567 / 16.825 | 0.875 / 0.898 |
| OpenNeuro ON00400 | 40.546 / 42.937 | 25.211 / 22.895 | 0.708 / 0.639 |
| OpenNeuro ON02747 | 41.951 / 44.754 | 26.640 / 24.458 | 0.698 / 0.626 |

### <a id="haca3_plus"></a>

HACA3+（三方向与学习式融合 · 分进程完整计算）
- **仓库/文档链接 & 最新版本**：[MIDL 2026论文](https://proceedings.mlr.press/v315/hays26a.html) / [官方仓库](https://github.com/shays15/haca3-plus)。本机所用代码逐文件匹配稳定`main` HEAD `4ec722b8…`（2026-07-16）；官方主模型权重首次可见提交为2026-05-29（141.09MB），融合及eta权重为2026-05-28（0.16MB、29.77MB），本地文件与三份LFS SHA均完全一致。另有`3d`开发分支于2026-12-02更新且代码与main明显不同，三份权重仍相同；不把该未合并开发分支视为发布版。仓库无LICENSE文件/API license或Release，快照为5 stars/1 fork；论文CC-BY不等于代码/权重许可。本地审计：HACA3+ currentness JSON。
- **调用方式**：`先 runner.py haca_orientations haca_full --phase orientations，再 runner.py haca_split_fusion haca_fusion --orientations results/focused/haca_orientations`。
- **部署与资源实测**：CPU，方向推理156.097秒、融合7.352秒，总计163.449秒；进程树峰值RSS 3457.5MiB，exit=0；GPU峰值显存不适用。
- **安装方式**：作者建议Singularity；本机从源码pip隔离环境运行。该结果只验证64³非MNI测试裁块的执行与I/O，不是适用域质量通过；官方MNI 1mm输入要求和许可需先解决。
- **权重需求**：141.1 MB主模型与160 KB融合模型。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：脑MRI NIfTI，融合使用三份上游NIfTI。
- **图像维度与通道**：3D单通道，三个方向重建，batch 2。
- **尺寸与空间元数据要求**：官方要求MNI 1mm、192×224×192。本例为64³ FLAIR crop，输出扩展并复制原点，禁止按同网格叠加。
- **是否自带预处理**：部分。上游padding与强度归一，域适配需配准和相应预处理。
- **其他必需入参**：theta=[0.5,0.5]，eta默认[0.3,0.5]，融合缩放1000。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：三方向NIfTI、学习式融合NIfTI及JSON。
- **字段/数值物理含义**：非定量MRI相对强度，latent对比度参数没有特定序列标定。
- **本地实测真实输出样例**：HACA3+融合输出JSON记录输入/输出网格、融合模式与产物路径；实际NIfTI和资源记录见`results/focused/haca_split_fusion/`。
```json
{
  "input": "D:\\hdn\\zju\\261130\\visual_med_toolkit_eval\\samples\\focused\\mr.nii.gz",
  "validation_level": "fusion stage uses three orientation outputs; crop differs from MNI domain and output grid expands",
  "fusion": "learned",
  "orientation_source": "results/focused/haca_orientations",
  "file": "image_harmonized_fusion.nii.gz",
  "source_grid": {
    "shape": [
      64,
      64,
      64
    ],
    "spacing": [
      1.0,
      1.0,
      1.0
    ],
    "axes": [
      "R",
      "A",
      "S"
    ],
    "affine": [
      [
        1.0,
        0.0,
        0.0,
        -27.1500244140625
      ],
      [
        0.0,
        1.0,
        0.0,
        -21.560823440551758
      ],
      [
        0.0,
        0.0,
        1.0,
        -32.730709075927734
      ],
      [
        0.0,
        0.0,
        0.0,
        1.0
      ]
    ],
    "range": [
      0.0,
      235.0
    ],
    "mean": 104.81971740722656
  },
  "output_grid": {
    "shape": [
      192,
      224,
      192
    ],
    "spacing": [
      1.0,
      1.0,
      1.0
    ],
    "axes": [
      "R",
      "A",
      "S"
    ],
    "affine": [
      [
        1.0,
        0.0,
        0.0,
        -27.1500244140625
      ],
      [
        0.0,
        1.0,
        0.0,
        -21.560823440551758
      ],
      [
        0.0,
        0.0,
        1.0,
        -32.730709075927734
      ],
      [
        0.0,
        0.0,
        0.0,
        1.0
      ]
    ],
    "range": [
      0.0,
      7295.73486328125
    ],
    "mean": 146.46644592285156
  },
  "same_grid": false,
  "slice_jump_mean": 5.519362926483154
}
```
- **实测结论与限制**：分进程释放重建阶段内存，完整生成最终文件。MNI配准输入、目标序列参考和病灶保真仍需专项验证。

### <a id="maskgan"></a>

MaskGAN（MRI↔CT跨模态 · 可推理但定量质量未通过）
- **仓库/文档链接 & 最新版本**：[MICCAI 2023，2024公开检查点](https://github.com/hieuvmphan/MaskGAN)。本机运行证据：`results/focused/maskgan/`。
- **调用方式**：`python scripts/focused/runner.py maskgan maskgan`。
- **部署与资源实测**：CPU，原双向单张小样2.909秒 / 444.6MiB；1BC021/1BC066配对24层slab分别10.792/11.127秒、545.2/548.9MiB，exit=0；GPU峰值显存不适用。
- **安装方式**：现有Torch CPU、NiBabel、Pillow。直接实例化官方生成器，省去训练框架和Apex导入。
- **权重需求**：官方儿科脑包107,678,833 bytes；两个生成器各47,007,811 bytes，分别顺序加载。
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：基础wrapper读取两份NIfTI；另有`maskgan_synthrad_slab.py`读取配对MR/CT/mask NIfTI，并逐片推理一个24层轴位slab。
- **图像维度与通道**：2D单通道，resize为224×224。
- **尺寸与空间元数据要求**：基础官方wrapper输出224×224且无患者affine/spacing；本次配对QA wrapper把逐层预测映回输入243×271×24网格并复制CT affine，仅用于对齐评价，不恢复网络丢失的细节。
- **是否自带预处理**：部分。MRI裁剪到[0,2000]，CT按[-800,2000] HU裁剪，缩放至[-1,1]，输出按官方evaluation.py区间回映。
- **其他必需入参**：MRI输入与CT输入，分别调用G_A和G_B。
#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：基础双向推理为两个224×224 float32 NPY、预览PNG与JSON；配对slab QA另写预测float32 NPY/NIfTI（沿用CT affine）与压缩NPZ。
- **字段/数值物理含义**：MRI→CT数值按模型标称HU回映；CT→MRI为相对强度。
- **本地实测真实输出样例**：两个24层配对全slab结果见`1BC021`与`1BC066`：全mask MAE 209.37/225.33HU，软组织78.61/86.14HU，骨区797.94/762.80HU。单切片基础输出样例：
```json
{
  "input": "D:\\hdn\\zju\\261130\\visual_med_toolkit_eval\\samples\\focused\\mr.nii.gz",
  "results": {
    "mr_to_ct": {
      "input": "D:\\hdn\\zju\\261130\\visual_med_toolkit_eval\\samples\\focused\\mr.nii.gz",
      "shape": [
        224,
        224
      ],
      "range": [
        -799.9217529296875,
        911.2388916015625
      ],
      "network_keys": 54,
      "file": "mr_to_ct.npy",
      "unit": "model-mapped nominal HU",
      "source_clip": [
        0,
        2000
      ],
      "target_map": [
        -800,
        2000
      ]
    },
    "ct_to_mr": {
      "input": "D:\\hdn\\zju\\261130\\visual_med_toolkit_eval\\samples\\chest.nii.gz",
      "shape": [
        224,
        224
      ],
      "range": [
        0.0,
        1036.55517578125
      ],
      "network_keys": 54,
      "file": "ct_to_mr.npy",
      "unit": "relative MR signal",
      "source_clip": [
        -800,
        2000
      ],
      "target_map": [
        0,
        2000
      ]
    }
  },
  "validation_level": "pretrained pediatric brain generator forward on two domain-shift toy planes; 2D resize, no patient affine, no paired truth or HU QA"
}
```
- **实测结论与限制**：训练域为儿科脑。本机原接口测试用公开FLAIR裁块和胸部CT体模；另在SynthRAD训练发布两例（权重训练重叠未知）完成配对测试，中央轴位MAE 213.85/203.02HU，完整全视野共同区域仍劣于40HU常数基线。跨域、层间连续性、病灶保真及物理标定均不足以支持定量/临床使用。

### <a id="med2transformer"></a>

Med2Transformer（跨模态合成：脑 MRI→CT · 研究候选 / 不进低内存主力）
- **仓库/文档链接 & 最新版本**：[作者仓库](https://github.com/mobaidoctor/med2transformer) · [论文](https://arxiv.org/abs/2602.05387) · [作者权重分享](https://drive.google.com/drive/folders/1oUnoBVqE6z7LzQU7FdFWkjNaXpODmNPF)；作者称 ISBI 2026 接收，仓库最后提交 2026-04-05（commit 495fe19d78a6）。仓库无 LICENSE 声明，调用前需确认代码/权重使用条款。
- **调用方式**：Python CLI；作者入口 python inference.py --test_dir <患者目录父路径> --checkpoint_path <model_brain.pth> --save_dir <输出目录> --G_model Med2Transformer --depthSize 48 --ImageSize 128 --disx 10120。患者子目录中至少放 mr.nii.gz、mask.nii.gz；若提供 ct.nii.gz，官方脚本会额外计算比较指标。低内存局部质量复现：python scripts/focused/runner.py med2transformer_1bc014_impact_registered_sparse med2transformer_patch --sample-dir samples/focused/med2transformer_1bc014_impact_registered --disx 670000。
- **部署与资源实测**：
  - 安装方式：隔离 Python 环境；仓库 README 引用的 requirements.txt 不在仓库内，需自行补依赖并锁版本，不能视为纯 pip install 开箱部署。当前环境加载本地 CPU Torch 2.12.0，使用 kornia 0.9.2、pytorch-wavelets 1.3.0、timm 1.0.31、SimpleITK 2.5.8、pydicom 3.0.2、nibabel 5.5.0、scikit-image 0.26.0、PyWavelets 1.9.0。
  - 权重需求：脑模型单文件 56,205,777 bytes（约53.6 MiB），需从作者 Google Drive 下载；文件 SHA-256 为 676b6faeb2970970b34b05fb93f8f22b653541aea7132e475f6d013850141245。权重可在 CPU torch.load(map_location=cpu) 加载；未发现代码许可证声明。
  - 实测耗时与显存：官方流程默认全体素采样，在本机一例全体积 CPU 运行超过 1,800 秒未完成；稀疏 7–8 patch 运行 44.4–50.5 秒、进程树峰值 RSS 2,037.5–2,245.3 MiB，CPU 推理，未使用 GPU。patch仅覆盖约65.7–66.9%评估mask，资源数不能外推全体积。
 
#### 1. 输入格式详情（Input Spec）
- **支持文件格式**：作者脚本读取 NIfTI .nii.gz；患者目录要求 mr.nii.gz 和二值 mask.nii.gz，可选 ct.nii.gz 仅供脚本内参考指标计算。
- **图像维度与通道**：3D 单通道 MRI 强度体；单通道二值 ROI/body mask。模型按约48×128×128的3D块处理；作者内部张量/轴顺序为 Z,Y,X，而 NIfTI 文件数组通常呈 X,Y,Z。
- **尺寸与空间元数据要求**：整例尺寸必须容纳48×128×128块；MRI与mask形状匹配。为有效质量对照，MR、CT、mask须在相同解剖物理空间且 affine/spacing/origin/direction 一致。作者原入口不会替调用方完成可靠的跨模态配准。本地真实质量测试先应用公开 SynthRAD2023 IMPACT MR→planning-CT变换，并核验其落在CT固定网格；输入是1mm等体素样例，不能据此声称模型对任意spacing稳健。
- **是否自带预处理**：**部分自带**。官方入口从mask中抽样patch坐标、裁剪并按作者实现将MRI强度归一化到[0,255]模型输入；会限制输出到约[-1000,2000 HU]。不做DICOM读取、方向统一、跨模态配准、可靠HU校准或完整物理空间一致性验证。调用方须先转为NIfTI、完成配准、确认mask非空并核查MRI强度分布与作者训练预处理匹配。
- **其他必需入参**：模型任务 Med2Transformer、patch深度48、平面尺寸128、稀疏度 disx；MRI/CT配对评分还需对齐后的真值CT。脚本默认会把CT作为推理测试集的可选标签使用，不应将其误认为纯无标签部署接口已经过验证。

#### 2. 输出格式详情（Output Spec）
- **输出载体与数据类型**：每例输出 NIfTI-1 .nii.gz，命名 <case>_predCT.nii.gz；图像预测为单通道浮点体。作者控制台另打印 MAE、SSIM、PSNR 文本；质量复算和patch坐标由本地验证适配器写入 JSON。
- **字段/数值物理含义**：强度按作者代码映射为名义HU（截断范围约−1000…2000），不代表经CT扫描仪/剂量学验证的可互换HU校准。坐标属于NIfTI物理空间；本地输入MR已注册到planning CT网格时，输出逐patch写回该网格。稀疏运行未预测区域不构成模型输出，不能用补零体误差代表全体积。
- **本地实测真实输出样例**：results/focused/med2transformer_1bc014_impact_registered_sparse/quality.json中的真实结果片段：case 1BC014、8个patch、mask coverage 0.6685775698；覆盖mask MAE 88.4989 HU，空气MAE 94.0847 HU，软组织MAE 47.6508 HU，骨MAE 251.4501 HU。同一真实软组织区域常数40 HU基线MAE 42.1933 HU，因此本例软组织指标未胜过简单基线。三病例共同物理patch并集对照见 med2transformer_registered_common_patch_3case_compare.json。

**质量等级依据**：虽属近期方法且权重小、CPU局部patch能复现，但无仓库许可证、依赖清单缺失、全体积CPU运行超时、作者拆分名单未知；同配准三例的软组织MAE均差于TotalSynth和常数40 HU基线。保留研究对照，不推荐为默认MRI→CT或放疗剂量输入。


## 统一封装入口：adapter ID 与依赖环境

以下 11 个工具 ID 可通过 `visual-med run` 调用。

| 工具 ID | 任务/入包状态 | 独立依赖档案 | 统一命令模板 |
|---|---|---|---|
| `polyp_yolo26s` | 推荐/条件研究；YOLO adapter | `detection-py311.txt` + CPU PyTorch + 外部 `.pt` 权重 | `visual-med run --tool polyp_yolo26s --input frame.png --weights model.pt --out out` |
| `kvasir_yolo` | 对照候选；YOLO adapter | `detection-py311.txt` + CPU PyTorch + 匹配权重 | 同上，将 ID 换为 `kvasir_yolo` |
| `true_colon_yolo` | 对照候选；YOLO adapter | `detection-py311.txt` + CPU PyTorch + 匹配权重 | 同上，将 ID 换为 `true_colon_yolo` |
| `cepha29_onnx` | 条件研究 adapter | `landmark-py311.txt` + 外部 ONNX 权重 | `visual-med run --tool cepha29_onnx --input ceph.png --weights cepha.onnx --out out` |
| `monai_luna16` | 研究基线 adapter | `lung-py311.txt` + CPU PyTorch + TorchScript Bundle | `visual-med run --tool monai_luna16 --input roi.nii.gz --weights model.ts --out out` |
| `sitk_n4` | 确定性校正 adapter | `core-py311.txt` | `visual-med run --tool sitk_n4 --input mr.nii.gz --mask mask.nii.gz --out out` |
| `sitk_bspline_baseline` | 插值基线 adapter | `core-py311.txt` | `visual-med run --tool sitk_bspline_baseline --input mr.nii.gz --spacing-mm 1 --out out` |
| `sitk_diffusion` | 平滑对照 adapter | `core-py311.txt` | `visual-med run --tool sitk_diffusion --input volume.nii.gz --out out` |
| `bm3d` | 条件研究 adapter | `restoration-py311.txt` | `visual-med run --tool bm3d --input volume.nii.gz --sigma 4 --out out` |
| `bm4d` | 条件研究 adapter | `restoration-py311.txt` | `visual-med run --tool bm4d --input volume.nii.gz --sigma 4 --out out` |
| `totalsynth` | 匹配协议下研究 adapter | `crossmodal-py311.txt` | `visual-med run --tool totalsynth --input registered_mr.nii.gz --mode MR --ensemble 5 --out out` |

其余 18 项为 `reference_only`，CLI 在创建输出目录前拒绝调用。
