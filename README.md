# YOLO Inference Optimization
### Benchmarking PyTorch, ONNX Runtime, and TensorRT for GPU-Accelerated Object Detection

## 📌 Overview

Deploying deep learning models in real-world applications requires more than achieving high prediction accuracy. In latency-sensitive applications such as autonomous systems, robotics, and real-time video analytics, **inference speed, memory efficiency, and hardware utilization** are equally important.

This project investigates how different inference frameworks and numerical precisions affect the performance of YOLO-based object detection models on NVIDIA GPUs.

Using **YOLO11** as a reference architecture, the project benchmarks three inference backends:

- **PyTorch:** The baseline framework used for model development and inference.
- **ONNX Runtime:** A cross-platform inference engine designed to execute optimized computational graphs.
- **TensorRT:** NVIDIA's high-performance inference SDK, designed to optimize neural network execution on NVIDIA GPUs.

The goal is to evaluate the trade-offs between **inference latency, throughput, memory consumption, and detection accuracy**, while developing a reproducible benchmarking pipeline.

All GPU experiments are conducted using **Google Colab**, allowing the evaluation of different inference backends without requiring dedicated local GPU hardware.

---

## 🎯 Objectives

The project aims to answer the following research questions:

1. **Inference Performance:** How do PyTorch, ONNX Runtime, and TensorRT compare in terms of inference latency and throughput?
2. **Numerical Precision:** What is the impact of FP32, FP16, and INT8 inference on performance and detection accuracy?
3. **Model Complexity:** How do inference optimizations scale across different YOLO model sizes?
4. **Batch Processing:** How does batch size affect GPU utilization, latency, and throughput?
5. **Accuracy vs. Speed:** Which configurations provide the best trade-off between computational efficiency and detection accuracy?

Beyond raw performance comparisons, this project aims to identify the factors influencing inference efficiency and understand the optimizations implemented by different execution backends.

---

## 🛠️ Technologies

| Category | Technologies |
|---|---|
| Deep Learning | PyTorch, Ultralytics YOLO11 |
| Inference Engines | ONNX Runtime, NVIDIA TensorRT |
| GPU Computing | NVIDIA CUDA |
| Model Optimization | FP16, INT8 Quantization |
| Evaluation | COCO Dataset, mAP50-95 |
| Benchmarking | Python, NumPy, Pandas |
| Visualization | Matplotlib |
| Environment | Google Colab, Linux |

---

## 🧪 Methodology

To ensure meaningful comparisons, all inference backends are evaluated under controlled experimental conditions.

### 1. Model Selection

YOLO11 is selected as the reference object detection architecture.

Experiments initially focus on **YOLO11n**, the lightweight variant, before extending the evaluation to larger models.

All implementations use the same pretrained weights to ensure that performance differences originate primarily from the inference backend and numerical precision rather than model architecture.

### 2. Inference Configurations

The following configurations are considered:

| Backend | Precision | Description |
|---|---|---|
| PyTorch | FP32 | Baseline inference |
| PyTorch | FP16 | Half-precision inference |
| ONNX Runtime | FP32 | CUDA Execution Provider |
| TensorRT | FP16 | GPU-optimized inference engine |
| TensorRT | INT8 | Quantized inference with calibration |

*Configurations will be benchmarked progressively as they are implemented and validated.*

### 3. Performance Metrics

Each configuration is evaluated using the following metrics:

| Metric | Description |
|---|---|
| Mean Latency (ms) | Average execution time per inference |
| P50 Latency (ms) | Median inference latency |
| P95 Latency (ms) | 95th percentile inference latency |
| Throughput (images/s) | Number of images processed per second |
| GPU Memory (MB) | GPU memory consumption |
| mAP50-95 | Object detection accuracy across IoU thresholds |

### 4. Benchmarking Protocol

To minimize measurement bias, experiments follow a consistent protocol:

- Identical model architecture and pretrained weights.
- Identical input resolution and batch size.
- GPU warmup before collecting latency measurements.
- CUDA synchronization when required.
- Multiple benchmark runs to evaluate measurement stability.
- Hardware and software configurations recorded for reproducibility.

Two complementary benchmarking approaches are considered:

**Model-only inference:** Measures neural network execution independently of image preprocessing and postprocessing.

**End-to-end inference:** Measures the complete prediction pipeline, including preprocessing, model execution, and postprocessing.

Since Google Colab provides dynamically allocated GPU resources, comparisons are performed on the same GPU within a single session whenever possible.

---

## 📊 Results

*Experiments are currently in progress.*

Results will include:

- Inference latency comparisons across backends.
- Throughput measurements at different batch sizes.
- FP32, FP16, and INT8 performance comparisons.
- Detection accuracy evaluation on COCO.
- Speed-accuracy trade-off visualizations.

All benchmark results will be published alongside the corresponding experimental configurations to ensure reproducibility.