# MobileNetV2 的 FP16 与 CUDA Graph 对照实验

实验在 Windows 笔记本的 RTX 3050 Laptop GPU（4 GB）上执行。本目录提供四组实验脚本和已发布的统计结果。模型、样图与运行环境的获取方式见[项目首页](../../README.md#复现)。

## 在本机复跑

准备好环境与数据后，从仓库根目录用配置好的 Python 启动实验。

```powershell
python -B code/TensorRT2/benchmark.py
```

脚本构建两个引擎，并在新的时间戳目录保存结果。用 `--baseline-engine <计划文件>` 复用已存的默认引擎。用 `--summarize <完整运行目录>` 可从本机保存的逐次计时和输出重算统计。

## 对照设计

| 配置 | TensorRT 引擎 | CUDA Graph |
|---|---|---|
| 原基线 | 默认 FP32 引擎，允许 TF32。历史实验复用了上一轮的引擎 | 关闭 |
| 仅 FP16 | 同一 ONNX 通过 `--fp16` 构建的混合精度引擎 | 关闭 |
| 仅 CUDA Graph | 同原基线 | 开启 |
| FP16 + CUDA Graph | 同仅 FP16 | 开启 |

四组均使用同一二进制输入、`1×3×224×224`、单推理流及主机与 GPU 之间的数据传输。每组跑四次。每个区组运行四组各一次，每组在四个运行位置各出现一次。每次预热 500 ms，正式测量约 10 秒。Graph 组的日志核对实际捕获成功。环境文件保存引擎和输入的 SHA-256，GPU 状态文件记录各次测量前后的温度、SM 时钟和性能状态。

- **延迟**是 trtexec 的 H2D、GPU 计算和 D2H 时间之和。将每组正式计时记录合并计算均值与百分位数，逐轮校对记录数和均值。
- **吞吐量**按该组所有正式推理次数除以各次主机计时之和。
- **GPU 计算和 CPU 提交均值**以该轮样本数加权。CPU 提交与 GPU 执行可以重叠。
- **输出一致性**使用六张样图的 1,000 个类别原始分数，比较 ONNX Runtime CPU 和本轮 TensorRT 原基线。记录 Top-1、Top-5 集合、Top-5 顺序、分数误差和 Softmax 最大概率误差。图像来自上一轮 PyTorch Hub 样图和本机 scikit-image 样例。样图仅用于输出回归，正式计时重复使用同一张狗图。

## 实测结果

2026 年 12 月 18 日完成四组共 16 次测量，计入 274,428 次正式推理。

| 配置 | 平均延迟（ms） | P95（ms） | P99（ms） | 吞吐量（张/秒） | 吞吐变化 |
|---|---:|---:|---:|---:|---:|
| 原基线 | 0.769 | 0.901 | 1.057 | 1,203.48 | 基准 |
| 仅 FP16 | 0.555 | 0.658 | 0.902 | 1,625.27 | +35.0% |
| 仅 CUDA Graph | 0.599 | 0.609 | 0.871 | 1,522.28 | +26.5% |
| FP16 + CUDA Graph | 0.338 | 0.345 | 0.357 | 2,508.89 | +108.5% |

组合配置的平均延迟较当日基线缩短 56.1%，P95 缩短 61.7%。单独启用 FP16 后，GPU 计算均值由 0.714 ms 降至 0.499 ms。单独启用 CUDA Graph 后，CPU 提交均值由 0.528 ms 降至 0.011 ms。GPU 计算时间来自设备事件，区间可能包含内核间的空隙。

四组与 ONNX Runtime CPU 参考比较，六张图的 Top-1 和 Top-5 顺序全部一致。FP16 组与 CPU 的最大原始分数差为 0.14388，与原基线的最大差为 0.12100。同一引擎开关 CUDA Graph 后，六张图的导出分数逐项相同。

仓库包含汇总、逐轮与逐图统计。下表也列出实跑目录产生的原始文件。

| 文件 | 内容 |
|---|---|
| `summary.json` | 四组性能、相对基线的变化及样图一致性汇总 |
| `comparison.csv`、`rounds.csv` | 对照结果和 16 次测量明细 |
| `output_consistency.csv`、`graph_consistency.csv` | 逐图比较与同引擎开关 Graph 的对照 |
| `round*_times.json` | 每条正式推理的原始计时 |
| `round*.log`、`build_fp16.log` | 推理配置、Graph 捕获及引擎构建日志 |
| `inputs/`、`check_*.json`、`round*.json` | 输入张量、CPU 参考分数和 TensorRT 导出分数 |
| `environment.json`、`gpu_samples.json` | 依赖版本、引擎哈希、运行顺序和 GPU 状态 |

实现和指标定义参照 [TensorRT 10.x trtexec 文档](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/reference/command-line-programs.html) 和 [CUDA Graph 文档](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/performance/optimization.html#cuda-graphs)。图片出处见 [PyTorch Hub](https://github.com/pytorch/hub/blob/master/images/dog.jpg) 和 [scikit-image 样例文档](https://scikit-image.org/docs/stable/api/skimage.data.html)。
