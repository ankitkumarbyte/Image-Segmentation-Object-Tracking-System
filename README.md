# 🏭 Industrial Vision System — Real-Time Image Segmentation & Object Tracking

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-005CED?style=for-the-badge&logo=onnx&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**Production-grade computer vision pipeline for automated industrial quality inspection.**  
Segments, tracks, and classifies goods across image sequences with sub-50ms inference latency.

[📖 Documentation](#documentation) • [🚀 Quickstart](#quickstart) • [📊 Benchmarks](#benchmarks) • [🤝 Contributing](#contributing)

</div>

---

## 📌 Overview

This system delivers **end-to-end automated visual inspection** for industrial manufacturing lines. It combines instance segmentation (Mask R-CNN / YOLOv8-Seg), multi-object tracking (DeepSORT / ByteTrack), and a configurable evaluation harness — replacing manual inspection with a scalable, auditable ML pipeline.

### Key Capabilities

| Feature | Detail |
|---|---|
| **Instance Segmentation** | Mask R-CNN, YOLOv8-Seg, SAM (Segment Anything) |
| **Multi-Object Tracking** | DeepSORT, ByteTrack with Re-ID embeddings |
| **Inference Speed** | ~28ms per frame on RTX 3080 (35+ FPS) |
| **Evaluation Metrics** | mAP, IoU, MOTA, MOTP, IDF1, Precision, Recall |
| **Deployment** | ONNX export, TensorRT optimization, Docker, REST API |
| **Industrial Support** | Conveyor belt sequences, defect detection, SKU tracking |

---

## 🏗️ Architecture

```
industrial-vision-system/
│
├── src/
│   ├── segmentation/           # Segmentation models & inference
│   │   ├── maskrcnn.py         # Mask R-CNN wrapper
│   │   ├── yolov8_seg.py       # YOLOv8 segmentation
│   │   ├── sam_wrapper.py      # Segment Anything Model integration
│   │   └── ensemble.py         # Model ensemble logic
│   │
│   ├── tracking/               # Object tracking algorithms
│   │   ├── deepsort.py         # DeepSORT tracker
│   │   ├── bytetrack.py        # ByteTrack (high-performance)
│   │   ├── reid_model.py       # Re-Identification embeddings
│   │   └── kalman_filter.py    # Kalman filter state estimation
│   │
│   ├── evaluation/             # Metrics & benchmarking
│   │   ├── metrics.py          # IoU, mAP, MOTA, IDF1
│   │   ├── evaluator.py        # Full evaluation pipeline
│   │   └── visualizer.py       # Annotation & result visualizer
│   │
│   ├── pipeline/               # End-to-end orchestration
│   │   ├── inference_engine.py # Core inference loop
│   │   ├── stream_processor.py # Video stream handling
│   │   └── api.py              # FastAPI REST interface
│   │
│   └── utils/
│       ├── config.py           # Config management (Hydra)
│       ├── logger.py           # Structured logging
│       ├── data_loader.py      # Dataset loaders (COCO, custom)
│       └── preprocessing.py    # Image preprocessing utilities
│
├── configs/
│   ├── base.yaml               # Base configuration
│   ├── maskrcnn.yaml           # Mask R-CNN specific config
│   ├── yolov8.yaml             # YOLOv8 config
│   └── tracking.yaml           # Tracker config
│
├── tests/
│   ├── unit/                   # Unit tests per module
│   └── integration/            # End-to-end pipeline tests
│
├── scripts/
│   ├── train.py                # Training entry point
│   ├── evaluate.py             # Evaluation entry point
│   ├── export_onnx.py          # ONNX export script
│   └── benchmark.py            # Latency benchmarking
│
├── notebooks/
│   └── demo_pipeline.ipynb     # Interactive demo notebook
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── setup.py
```

---

## 🚀 Quickstart

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/industrial-vision-system.git
cd industrial-vision-system

# Create virtual environment
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate

# Install dependencies
pip install -e ".[dev]"
```

### 2. Download Pretrained Weights

```bash
python scripts/download_weights.py --model yolov8-seg --variant medium
python scripts/download_weights.py --model deepsort-reid
```

### 3. Run Inference on a Video

```bash
python scripts/evaluate.py \
  --source assets/sample_conveyor.mp4 \
  --model yolov8 \
  --tracker bytetrack \
  --conf 0.45 \
  --save-output
```

### 4. Launch REST API

```bash
uvicorn src.pipeline.api:app --host 0.0.0.0 --port 8000 --workers 2
# Swagger docs at http://localhost:8000/docs
```

### 5. Docker (Production)

```bash
docker-compose up --build
```

---

## 📊 Benchmarks

Evaluated on **custom industrial dataset** (15,000 frames, 8 SKU classes, conveyor belt environment):

### Segmentation Performance

| Model | mAP@50 | mAP@50:95 | FPS (GPU) | FPS (CPU) | Model Size |
|---|---|---|---|---|---|
| Mask R-CNN (ResNet-50) | 71.4% | 52.1% | 12 | 2 | 178MB |
| Mask R-CNN (ResNet-101) | 75.8% | 56.3% | 8 | 1 | 246MB |
| **YOLOv8m-Seg** | **78.2%** | **58.7%** | **35** | **6** | **52MB** |
| YOLOv8l-Seg | 80.1% | 61.4% | 22 | 4 | 87MB |
| Ensemble (v8m + MRCNN) | 82.3% | 63.1% | 10 | — | — |

### Tracking Performance (MOT Metrics)

| Tracker | MOTA ↑ | MOTP ↑ | IDF1 ↑ | ID Sw. ↓ | FPS |
|---|---|---|---|---|---|
| SORT | 61.3 | 78.4 | 58.2 | 312 | 42 |
| **DeepSORT** | **71.8** | **81.2** | **69.4** | **94** | **28** |
| ByteTrack | 74.6 | 82.9 | 72.1 | 67 | 38 |

> **Hardware**: NVIDIA RTX 3080 10GB, Intel i9-11900K, 32GB RAM

---

## ⚙️ Configuration

All configs managed via **Hydra**. Override any parameter from CLI:

```bash
# Example: Switch tracker, adjust confidence
python scripts/evaluate.py \
  tracker=bytetrack \
  model.conf_threshold=0.5 \
  tracker.max_age=30
```

`configs/base.yaml`:
```yaml
model:
  name: yolov8          # maskrcnn | yolov8 | ensemble
  variant: medium       # small | medium | large
  conf_threshold: 0.45
  iou_threshold: 0.45
  device: cuda          # cuda | cpu | mps

tracker:
  name: bytetrack       # deepsort | bytetrack | sort
  max_age: 30
  min_hits: 3
  iou_threshold: 0.3

evaluation:
  metrics: [mAP, IoU, MOTA, MOTP, IDF1, precision, recall]
  save_results: true
  output_dir: runs/eval

pipeline:
  batch_size: 4
  input_size: [640, 640]
  half_precision: true   # FP16 inference
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v --cov=src --cov-report=html

# Unit tests only
pytest tests/unit/ -v

# Integration tests
pytest tests/integration/ -v -m "not slow"
```

**Test coverage target: ≥ 85%**

---

## 📡 REST API

The system exposes a **FastAPI** interface for integration with factory MES/SCADA systems:

```http
POST /api/v1/infer
Content-Type: multipart/form-data

Response:
{
  "frame_id": 142,
  "detections": [
    {
      "track_id": 7,
      "class": "SKU_A",
      "confidence": 0.91,
      "bbox": [120, 45, 280, 210],
      "mask_rle": "...",
      "iou": 0.87
    }
  ],
  "inference_ms": 27.4,
  "timestamp": "2024-01-15T10:32:11.204Z"
}
```

Full API reference at `/docs` (Swagger UI).

---

## 🏭 Industrial Use Cases

- **Defect Detection** — Surface anomaly segmentation on production lines
- **SKU Counting & Sorting** — Real-time inventory tracking on conveyors
- **Bin Picking** — Object pose estimation support for robotic arms
- **Compliance Inspection** — Label and packaging verification
- **Safety Monitoring** — PPE detection and zone intrusion alerts

---

## 📁 Dataset Format

Supports **COCO JSON**, **YOLO `.txt`**, and custom industrial formats:

```
datasets/
├── train/
│   ├── images/
│   └── labels/          # YOLO format or COCO JSON
├── val/
└── annotations.json     # COCO instance segmentation format
```

Custom dataset registration:
```python
from src.utils.data_loader import register_dataset

register_dataset(
    name="conveyor_sku_v2",
    root="datasets/conveyor_sku_v2",
    format="coco",
    split_ratio=(0.8, 0.1, 0.1)
)
```

---

## 🚢 Deployment

### Export to ONNX / TensorRT

```bash
# ONNX export
python scripts/export_onnx.py --model yolov8 --input-size 640

# TensorRT optimization (requires TRT installed)
python scripts/export_onnx.py --model yolov8 --trt --fp16
```

### Docker Compose (GPU-enabled)

```bash
# Requires NVIDIA Container Toolkit
docker-compose -f docker-compose.yml up --build

# Services:
# - vision-api     : FastAPI inference server (port 8000)
# - prometheus      : Metrics scraping (port 9090)
# - grafana         : Monitoring dashboard (port 3000)
```

---

## 📈 Monitoring

Built-in **Prometheus + Grafana** integration for production observability:

- Frame throughput (FPS)
- Per-class detection counts
- Inference latency (p50 / p95 / p99)
- ID switch rate (tracker stability)
- GPU utilization

---

## 🤝 Contributing

```bash
# Fork → Branch → Code → Test → PR
git checkout -b feature/your-feature
pytest tests/ -v
git commit -m "feat: add ByteTracker confidence decay"
git push origin feature/your-feature
```

Please follow [Conventional Commits](https://www.conventionalcommits.org/) and ensure CI passes.

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">
Built for production. Optimized for scale. Designed for industry.
</div>
