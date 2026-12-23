# MobileNetV2 TensorRT 推理优化

在一台 Windows 笔记本的 RTX 3050 Laptop GPU（4 GB）上，用 TensorRT 10.8 运行预训练 MobileNetV2，比较 FP16 混合精度与 CUDA Graph 对推理的影响。FP16 在构建引擎时为支持的层开放低精度实现。CUDA Graph 在运行时重放已捕获的 GPU 工作，减少 CPU 提交开销。

## 实测结果

每组交错测量四次，固定单流和 `batch=1`，保留主机和设备之间的数据传输。

| 配置 | 平均延迟（ms） | P95（ms） | 吞吐量（张/秒） | 吞吐变化 |
|---|---:|---:|---:|---:|
| 原基线（FP32，允许 TF32） | 0.769 | 0.901 | 1,203.48 | 基准 |
| 仅 FP16 | 0.555 | 0.658 | 1,625.27 | +35.0% |
| 仅 CUDA Graph | 0.599 | 0.609 | 1,522.28 | +26.5% |
| **FP16 + CUDA Graph** | **0.338** | **0.345** | **2,508.89** | **+108.5%** |

两项同时开启后，平均延迟和 P95 分别缩短 56.1% 和 61.7%。四组的 Top-1 与 Top-5 顺序在六张样图上均与 ONNX Runtime CPU 参考一致。六张样图用于输出一致性检查，完整模型准确率需要带标签的验证集。延迟统计覆盖数据传输和 GPU 计算，图像预处理、引擎构建及预热单独发生。详见 [优化对照实验](code/TensorRT2/README.md)。

## 复现

复现环境为 Windows x64、Python 3.12、CUDA Toolkit 11.8、[TensorRT 10.8.0.43 Windows CUDA 11.x ZIP](https://developer.nvidia.com/tensorrt/download/10x) 和 NVIDIA GPU。解压 TensorRT 后，把下面的 `TENSORRT_HOME` 设为含有 `bin/trtexec.exe` 与 `lib/` 的目录。从仓库根目录运行 PowerShell 命令。

```powershell
$env:TENSORRT_HOME = 'C:\SDK\TensorRT-10.8.0.43'
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe code/fetch_assets.py
.\.venv\Scripts\python.exe -B code/TensorRT/baseline.py
.\.venv\Scripts\python.exe -B code/TensorRT2/benchmark.py
```

资源下载脚本从上游获取模型、样图和标签，并逐一核对 SHA-256。四组实验默认各构建一次默认 FP32 引擎和 FP16 引擎。用 `--baseline-engine <位置>` 可以复用之前生成的、与本机 TensorRT 和 GPU 兼容的默认引擎。每次实跑会生成一个独立的结果目录，包含日志和逐次计时。

## 项目内容

- [基线复现](code/TensorRT/README.md)和[最初基线统计](code/TensorRT/results/20261217-220106/summary.json)。
- [四组实验脚本](code/TensorRT2/benchmark.py)、[性能对比](code/TensorRT2/results/20261218-120824/comparison.csv)和[逐图输出对照](code/TensorRT2/results/20261218-120824/output_consistency.csv)。
- [汇报 PPT](ppt/MobileNetV2_TensorRT_优化实验.pptx)包含部署流程、基线、优化原理、四组结果和输出一致性。

上游资源见 [NVIDIA TensorRT](https://github.com/NVIDIA/TensorRT/tree/release/10.8/samples/trtexec)、[ONNX Model Zoo](https://huggingface.co/onnxmodelzoo/mobilenetv2-12)、[PyTorch Hub](https://github.com/pytorch/hub) 和 [scikit-image 样例](https://scikit-image.org/docs/stable/api/skimage.data.html)。
