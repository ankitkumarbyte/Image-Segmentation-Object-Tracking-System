"""
YOLOv8 Instance Segmentation Wrapper
=====================================
Production-grade wrapper around Ultralytics YOLOv8-Seg with support for
FP16 inference, batch processing, ONNX export, and industrial preprocessing.
"""

from __future__ import annotations

import time
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO

logger = logging.getLogger(__name__)


@dataclass
class SegmentationResult:
    """Structured output from a single inference pass."""

    frame_id: int
    boxes: np.ndarray          # (N, 4) — xyxy format
    scores: np.ndarray         # (N,)
    class_ids: np.ndarray      # (N,)
    masks: Optional[np.ndarray]  # (N, H, W) binary masks — None if no detections
    class_names: list[str]
    inference_ms: float
    image_shape: tuple[int, int]  # (H, W)

    @property
    def num_detections(self) -> int:
        return len(self.boxes)

    def to_dict(self) -> dict:
        return {
            "frame_id": self.frame_id,
            "num_detections": self.num_detections,
            "inference_ms": round(self.inference_ms, 2),
            "detections": [
                {
                    "bbox": self.boxes[i].tolist(),
                    "score": float(self.scores[i]),
                    "class_id": int(self.class_ids[i]),
                    "class_name": self.class_names[int(self.class_ids[i])],
                }
                for i in range(self.num_detections)
            ],
        }


class YOLOv8Segmentor:
    """
    Production wrapper for YOLOv8 instance segmentation.

    Supports:
    - FP16 / FP32 inference
    - Batch inference
    - ONNX / TensorRT export
    - Industrial preprocessing (CLAHE, denoising)
    - Configurable NMS parameters

    Usage:
        segmentor = YOLOv8Segmentor.from_pretrained("yolov8m-seg.pt")
        result = segmentor.infer(frame, frame_id=0)
    """

    SUPPORTED_VARIANTS = {"nano", "small", "medium", "large", "xlarge"}
    VARIANT_MAP = {"nano": "n", "small": "s", "medium": "m", "large": "l", "xlarge": "x"}

    def __init__(
        self,
        weights_path: str | Path,
        conf_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        device: str = "auto",
        input_size: int = 640,
        half_precision: bool = True,
        apply_industrial_preprocessing: bool = True,
        max_detections: int = 300,
    ) -> None:
        self.weights_path = Path(weights_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        self.half_precision = half_precision
        self.apply_industrial_preprocessing = apply_industrial_preprocessing
        self.max_detections = max_detections

        self.device = self._resolve_device(device)
        self.model = self._load_model()
        self.class_names: list[str] = list(self.model.names.values())

        logger.info(
            "YOLOv8Segmentor initialized | device=%s | classes=%d | fp16=%s",
            self.device, len(self.class_names), self.half_precision,
        )

    # ------------------------------------------------------------------
    # Class methods
    # ------------------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls,
        variant: str = "medium",
        **kwargs,
    ) -> "YOLOv8Segmentor":
        """Load a pretrained YOLOv8-seg model by variant name."""
        if variant not in cls.SUPPORTED_VARIANTS:
            raise ValueError(f"variant must be one of {cls.SUPPORTED_VARIANTS}")
        tag = cls.VARIANT_MAP[variant]
        weights = f"yolov8{tag}-seg.pt"
        logger.info("Loading pretrained weights: %s", weights)
        return cls(weights_path=weights, **kwargs)

    # ------------------------------------------------------------------
    # Core inference
    # ------------------------------------------------------------------

    def infer(self, frame: np.ndarray, frame_id: int = 0) -> SegmentationResult:
        """
        Run segmentation on a single BGR frame.

        Args:
            frame: BGR image as numpy array (H, W, 3).
            frame_id: Identifier for this frame (used in logging/tracking).

        Returns:
            SegmentationResult with boxes, masks, scores, class IDs.
        """
        if self.apply_industrial_preprocessing:
            frame = self._preprocess(frame)

        t0 = time.perf_counter()
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.input_size,
            half=self.half_precision and (self.device != "cpu"),
            max_det=self.max_detections,
            verbose=False,
        )
        inference_ms = (time.perf_counter() - t0) * 1000

        return self._parse_results(results[0], frame_id, inference_ms, frame.shape[:2])

    def infer_batch(
        self, frames: list[np.ndarray], start_frame_id: int = 0
    ) -> list[SegmentationResult]:
        """Batch inference across multiple frames."""
        if self.apply_industrial_preprocessing:
            frames = [self._preprocess(f) for f in frames]

        t0 = time.perf_counter()
        results = self.model.predict(
            frames,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            imgsz=self.input_size,
            half=self.half_precision and (self.device != "cpu"),
            max_det=self.max_detections,
            verbose=False,
        )
        total_ms = (time.perf_counter() - t0) * 1000
        per_frame_ms = total_ms / len(frames)

        return [
            self._parse_results(r, start_frame_id + i, per_frame_ms, frames[i].shape[:2])
            for i, r in enumerate(results)
        ]

    # ------------------------------------------------------------------
    # Export utilities
    # ------------------------------------------------------------------

    def export_onnx(self, output_path: str | Path, opset: int = 17) -> Path:
        """Export model to ONNX format for cross-platform deployment."""
        output_path = Path(output_path)
        self.model.export(
            format="onnx",
            imgsz=self.input_size,
            half=self.half_precision,
            opset=opset,
            simplify=True,
        )
        logger.info("ONNX model exported to: %s", output_path)
        return output_path

    def export_tensorrt(self, output_path: str | Path) -> Path:
        """Export model to TensorRT engine (requires TRT installation)."""
        output_path = Path(output_path)
        self.model.export(
            format="engine",
            imgsz=self.input_size,
            half=True,
            device=self.device,
        )
        logger.info("TensorRT engine exported to: %s", output_path)
        return output_path

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_model(self) -> YOLO:
        model = YOLO(str(self.weights_path))
        model.to(self.device)
        return model

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        return device

    @staticmethod
    def _preprocess(frame: np.ndarray) -> np.ndarray:
        """
        Industrial preprocessing: CLAHE contrast enhancement + denoising.
        Improves performance on low-contrast conveyor footage.
        """
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_channel = clahe.apply(l_channel)
        lab = cv2.merge((l_channel, a, b))
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        denoised = cv2.fastNlMeansDenoisingColored(enhanced, h=3, hColor=3)
        return denoised

    def _parse_results(
        self,
        result,
        frame_id: int,
        inference_ms: float,
        image_shape: tuple[int, int],
    ) -> SegmentationResult:
        boxes_data = result.boxes
        if boxes_data is None or len(boxes_data) == 0:
            return SegmentationResult(
                frame_id=frame_id,
                boxes=np.empty((0, 4)),
                scores=np.empty((0,)),
                class_ids=np.empty((0,), dtype=int),
                masks=None,
                class_names=self.class_names,
                inference_ms=inference_ms,
                image_shape=image_shape,
            )

        boxes = boxes_data.xyxy.cpu().numpy()
        scores = boxes_data.conf.cpu().numpy()
        class_ids = boxes_data.cls.cpu().numpy().astype(int)

        masks = None
        if result.masks is not None:
            masks = result.masks.data.cpu().numpy().astype(np.uint8)

        return SegmentationResult(
            frame_id=frame_id,
            boxes=boxes,
            scores=scores,
            class_ids=class_ids,
            masks=masks,
            class_names=self.class_names,
            inference_ms=inference_ms,
            image_shape=image_shape,
        )
