# MobileNetV2 在 RTX 3050 Laptop 上的 TensorRT 基线

按[项目首页](../../README.md#复现)准备环境后，在本目录用配置好的 Python 执行以下命令。每次重新构建引擎，并在 `results/日期-时间/` 下保存独立结果。

```powershell
python baseline.py
```

对本机新生成的完整运行目录，可以用 `python baseline.py --summarize <运行目录>` 重算统计。仓库附带历史汇总文件。

## 2026-12-17 实测

Windows，RTX 3050 Laptop 4 GB，驱动 566.14，CUDA Toolkit 11.8，TensorRT 10.8.0.43。trtexec 使用默认 FP32 配置，允许 TF32。单推理流，保留主机与设备间的数据传输。采用默认构建与执行策略，本轮只复现基线。

从 ONNX 文件构建引擎用时 19.47 秒，引擎大小 15.14 MiB。每轮加载同一份引擎，预热 500 毫秒，再连续测量约 10 秒。每次输入相同的 1×3×224×224 单张图像。以下时间单位为毫秒。

| 轮次 | 正式推理次数 | 吞吐量（张/秒） | 平均延迟 | P50 | P95 | P99 | GPU 计算均值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11,986 | 1198.35 | 0.771 | 0.757 | 0.913 | 1.083 | 0.715 |
| 2 | 12,026 | 1202.39 | 0.769 | 0.756 | 0.908 | 1.092 | 0.713 |
| 3 | 11,990 | 1198.83 | 0.770 | 0.757 | 0.899 | 1.112 | 0.715 |

三轮吞吐量的算术平均为 1199.86 张/秒。合并 36,002 条正式计时记录后，平均延迟 0.770 ms，P95 为 0.907 ms。trtexec 在三轮中均报告 GPU 计算时间波动，变异系数依次为 9.36%、9.66%、9.91%。

- 延迟由输入传输、GPU 计算和输出回传组成。图片读取与预处理、模型构建、引擎加载及预热均在计时范围外。CPU 提交可以和 GPU 执行重叠，Enqueue Time 单独列报。
- `rounds.csv` 的各轮统计来自 trtexec 日志。脚本逐轮检查原始时间记录的样本数与均值。汇总文件中 `round_means.p95_ms` 是各轮 P95 的算术平均，`pooled_p95_ms` 是全部样本的 P95，PPT 使用后者。
- ONNX Runtime CPU 和 TensorRT 使用相同的 RGB 裁剪与标准化张量。对两端的 1,000 个类别分数计算 Softmax 后，前五名顺序相同。首选类别均为萨摩耶，CPU 参考概率 83.030%，TensorRT 概率 83.019%。这只验证单张图片的输出一致性。
- 新运行生成 `build.log`、逐轮日志和逐次计时，以及 CPU 和 TensorRT 的原始分数。

## 来源和运行环境

- [NVIDIA TensorRT 10.8 Windows CUDA 11.x ZIP](https://developer.nvidia.com/tensorrt/download/10x) 提供本地 `TensorRT-10.8.0.43/` 下的 trtexec 和 DLL。脚本只在当前进程调整 PATH。需要恢复时，将该版 ZIP 命名为 `TensorRT-10.8.zip` 放到本目录，脚本在缺少可执行文件时解压所需组件。
- [NVIDIA TensorRT GitHub release/10.8](https://github.com/NVIDIA/TensorRT/tree/release/10.8/samples/trtexec) 提供 trtexec 源码。实际运行使用 NVIDIA 预编译程序。[官方指标定义](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/reference/command-line-programs.html)
- 下载脚本获取 [MobileNetV2 opset 12](https://huggingface.co/onnxmodelzoo/mobilenetv2-12/tree/main)、[PyTorch Hub 样图](https://github.com/pytorch/hub/blob/master/images/dog.jpg)和[类别列表](https://github.com/pytorch/hub/blob/master/imagenet_classes.txt)。基线 PPT 使用 [NVIDIA 官方部署图](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/_images/deploy-process-onnx.svg)。
- 本机使用 Python 3.12.4、NumPy 1.26.4、Pillow 10.3.0。项目内 `.reference/` 提供 ONNX Runtime 1.20.1 CPU 版。本机原有版本加载失败，脚本优先从本地目录导入。若需在全新的 Python 3.12 环境中重建依赖，可执行 `python -m pip install numpy==1.26.4 Pillow==10.3.0 onnxruntime==1.20.1`。
