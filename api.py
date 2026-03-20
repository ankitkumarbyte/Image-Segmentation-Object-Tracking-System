"""
FastAPI Inference REST Server
==============================
Production REST API for the industrial vision system.
Exposes segmentation + tracking endpoints, health checks, and Prometheus metrics.

Designed for integration with factory MES / SCADA systems via HTTP.
"""

from __future__ import annotations

import io
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

from ..segmentation.yolov8_seg import YOLOv8Segmentor
from ..tracking.bytetrack import ByteTracker
from ..utils.config import load_config
from ..utils.logger import setup_logging

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Prometheus metrics
# ─────────────────────────────────────────────────────────────────────────────

REQUESTS_TOTAL = Counter(
    "vision_requests_total", "Total inference requests", ["endpoint", "status"]
)
INFERENCE_LATENCY = Histogram(
    "vision_inference_latency_ms",
    "Inference latency in milliseconds",
    buckets=[5, 10, 20, 30, 50, 100, 200, 500],
)
DETECTIONS_PER_FRAME = Histogram(
    "vision_detections_per_frame",
    "Number of detections per frame",
    buckets=[0, 1, 2, 5, 10, 20, 50],
)

# ─────────────────────────────────────────────────────────────────────────────
# App lifecycle
# ─────────────────────────────────────────────────────────────────────────────

_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, clean up on shutdown."""
    setup_logging()
    cfg = load_config()

    logger.info("Loading segmentation model...")
    _state["segmentor"] = YOLOv8Segmentor(
        weights_path=cfg.model.weights_path,
        conf_threshold=cfg.model.conf_threshold,
        iou_threshold=cfg.model.iou_threshold,
        device=cfg.model.device,
        half_precision=cfg.model.half_precision,
    )

    logger.info("Initializing tracker...")
    _state["tracker"] = ByteTracker(
        max_age=cfg.tracker.max_age,
        min_hits=cfg.tracker.min_hits,
        iou_threshold=cfg.tracker.iou_threshold,
    )

    _state["frame_counter"] = 0
    logger.info("Vision API ready.")
    yield

    logger.info("Shutting down vision API.")
    _state.clear()


# ─────────────────────────────────────────────────────────────────────────────
# App definition
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Industrial Vision System API",
    description=(
        "Real-time image segmentation and multi-object tracking for industrial inspection.\n\n"
        "Supports single-frame inference and stateful multi-frame tracking sessions."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health_check():
    """Liveness probe — returns 200 if the API is operational."""
    return {"status": "ok", "model_loaded": "segmentor" in _state}


@app.get("/metrics", tags=["System"])
async def prometheus_metrics():
    """Prometheus scrape endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/api/v1/segment", tags=["Inference"])
async def segment_frame(
    file: Annotated[UploadFile, File(description="BGR image file (JPEG / PNG)")],
    conf: Annotated[float, Query(ge=0.1, le=1.0)] = 0.45,
):
    """
    Run instance segmentation on a single image frame.

    Returns bounding boxes, class labels, confidence scores,
    and Run-Length Encoded (RLE) masks for each detected object.
    """
    t_start = time.perf_counter()
    REQUESTS_TOTAL.labels(endpoint="segment", status="started").inc()

    frame = await _decode_image(file)
    _state["frame_counter"] += 1

    segmentor: YOLOv8Segmentor = _state["segmentor"]
    segmentor.conf_threshold = conf

    result = segmentor.infer(frame, frame_id=_state["frame_counter"])

    elapsed_ms = (time.perf_counter() - t_start) * 1000
    INFERENCE_LATENCY.observe(elapsed_ms)
    DETECTIONS_PER_FRAME.observe(result.num_detections)
    REQUESTS_TOTAL.labels(endpoint="segment", status="success").inc()

    return JSONResponse(content={
        **result.to_dict(),
        "total_ms": round(elapsed_ms, 2),
    })


@app.post("/api/v1/track", tags=["Inference"])
async def segment_and_track(
    file: Annotated[UploadFile, File(description="BGR image file (JPEG / PNG)")],
    conf: Annotated[float, Query(ge=0.1, le=1.0)] = 0.45,
    reset: Annotated[bool, Query(description="Reset tracker state")] = False,
):
    """
    Run segmentation + multi-object tracking on one frame.

    Call sequentially with consecutive frames to maintain track IDs across time.
    Pass `reset=true` on the first frame of a new sequence.
    """
    t_start = time.perf_counter()
    REQUESTS_TOTAL.labels(endpoint="track", status="started").inc()

    frame = await _decode_image(file)
    _state["frame_counter"] += 1

    tracker: ByteTracker = _state["tracker"]
    if reset:
        tracker.reset()
        _state["frame_counter"] = 1

    segmentor: YOLOv8Segmentor = _state["segmentor"]
    segmentor.conf_threshold = conf
    seg_result = segmentor.infer(frame, frame_id=_state["frame_counter"])

    tracked = tracker.update(
        boxes=seg_result.boxes,
        scores=seg_result.scores,
        class_ids=seg_result.class_ids,
        class_names=seg_result.class_names,
    )

    elapsed_ms = (time.perf_counter() - t_start) * 1000
    INFERENCE_LATENCY.observe(elapsed_ms)
    DETECTIONS_PER_FRAME.observe(len(tracked))
    REQUESTS_TOTAL.labels(endpoint="track", status="success").inc()

    return JSONResponse(content={
        "frame_id": _state["frame_counter"],
        "num_tracked": len(tracked),
        "tracks": [t.to_dict() for t in tracked],
        "inference_ms": round(seg_result.inference_ms, 2),
        "total_ms": round(elapsed_ms, 2),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })


@app.post("/api/v1/tracker/reset", tags=["Inference"])
async def reset_tracker():
    """Reset the tracker state. Call at the start of each new video sequence."""
    _state["tracker"].reset()
    _state["frame_counter"] = 0
    return {"status": "tracker reset", "active_tracks": 0}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

async def _decode_image(file: UploadFile) -> np.ndarray:
    if file.content_type not in ("image/jpeg", "image/png", "image/bmp"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported image type: {file.content_type}. Use JPEG or PNG.",
        )
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Failed to decode image.")
    return frame
