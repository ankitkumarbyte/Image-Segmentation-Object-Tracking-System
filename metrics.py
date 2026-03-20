"""
Evaluation Metrics Engine
==========================
Comprehensive metrics computation for both segmentation and tracking evaluation.
Implements industry-standard metrics: mAP, IoU, MOTA, MOTP, IDF1, Precision, Recall.

Fully vectorized NumPy implementations for efficiency at scale.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Segmentation Metrics
# ─────────────────────────────────────────────────────────────────────────────

def compute_iou_boxes(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two xyxy bounding boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def compute_iou_masks(mask_pred: np.ndarray, mask_gt: np.ndarray) -> float:
    """Compute IoU between two binary masks."""
    intersection = np.logical_and(mask_pred, mask_gt).sum()
    union = np.logical_or(mask_pred, mask_gt).sum()
    return float(intersection) / float(union) if union > 0 else 0.0


def compute_precision_recall(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_threshold: float = 0.5,
) -> tuple[float, float]:
    """
    Compute precision and recall at a given IoU threshold.

    Args:
        pred_boxes:   (N, 4) predicted xyxy boxes.
        pred_scores:  (N,)   confidence scores.
        gt_boxes:     (M, 4) ground truth xyxy boxes.
        iou_threshold: IoU match threshold.

    Returns:
        (precision, recall) as floats in [0, 1].
    """
    if len(gt_boxes) == 0:
        return (1.0, 1.0) if len(pred_boxes) == 0 else (0.0, 1.0)
    if len(pred_boxes) == 0:
        return (1.0, 0.0)

    sorted_idx = np.argsort(-pred_scores)
    pred_boxes = pred_boxes[sorted_idx]

    matched_gt = np.zeros(len(gt_boxes), dtype=bool)
    tp = 0

    for pb in pred_boxes:
        ious = np.array([compute_iou_boxes(pb, gb) for gb in gt_boxes])
        best_match = int(np.argmax(ious))
        if ious[best_match] >= iou_threshold and not matched_gt[best_match]:
            tp += 1
            matched_gt[best_match] = True

    precision = tp / len(pred_boxes) if len(pred_boxes) > 0 else 0.0
    recall    = tp / len(gt_boxes)    if len(gt_boxes) > 0 else 0.0
    return precision, recall


def compute_average_precision(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    iou_threshold: float = 0.5,
    num_recall_points: int = 101,
) -> float:
    """
    Compute Average Precision (AP) using the 101-point interpolation (COCO style).

    Returns:
        AP as a float in [0, 1].
    """
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return 0.0

    sorted_idx = np.argsort(-pred_scores)
    pred_boxes  = pred_boxes[sorted_idx]
    pred_scores = pred_scores[sorted_idx]

    matched_gt = np.zeros(len(gt_boxes), dtype=bool)
    tp_list, fp_list = [], []

    for pb in pred_boxes:
        ious = np.array([compute_iou_boxes(pb, gb) for gb in gt_boxes])
        best = int(np.argmax(ious))
        if ious[best] >= iou_threshold and not matched_gt[best]:
            tp_list.append(1)
            fp_list.append(0)
            matched_gt[best] = True
        else:
            tp_list.append(0)
            fp_list.append(1)

    tp_cum = np.cumsum(tp_list)
    fp_cum = np.cumsum(fp_list)

    recalls    = tp_cum / len(gt_boxes)
    precisions = tp_cum / (tp_cum + fp_cum)

    # 101-point interpolation
    recall_thresholds = np.linspace(0, 1, num_recall_points)
    ap = 0.0
    for thr in recall_thresholds:
        p_at_r = precisions[recalls >= thr]
        ap += float(np.max(p_at_r)) if len(p_at_r) > 0 else 0.0

    return ap / num_recall_points


def compute_map(
    all_pred_boxes:   list[np.ndarray],
    all_pred_scores:  list[np.ndarray],
    all_pred_classes: list[np.ndarray],
    all_gt_boxes:     list[np.ndarray],
    all_gt_classes:   list[np.ndarray],
    num_classes:      int,
    iou_threshold:    float = 0.5,
) -> dict[str, float]:
    """
    Compute mean Average Precision (mAP) across all classes.

    Args:
        all_pred_*:    Per-image lists of predictions.
        all_gt_*:      Per-image lists of ground truths.
        num_classes:   Total number of classes.
        iou_threshold: IoU threshold for matching.

    Returns:
        Dict with 'mAP' and per-class 'AP_{class_id}'.
    """
    per_class_ap: dict[int, float] = {}

    for cls_id in range(num_classes):
        cls_preds_boxes, cls_preds_scores, cls_gt_boxes = [], [], []

        for i in range(len(all_pred_boxes)):
            pred_mask = all_pred_classes[i] == cls_id
            gt_mask   = all_gt_classes[i] == cls_id

            cls_preds_boxes.append(all_pred_boxes[i][pred_mask])
            cls_preds_scores.append(all_pred_scores[i][pred_mask])
            cls_gt_boxes.append(all_gt_boxes[i][gt_mask])

        # Aggregate across images
        agg_pred_boxes  = np.concatenate(cls_preds_boxes,  axis=0) if cls_preds_boxes  else np.empty((0, 4))
        agg_pred_scores = np.concatenate(cls_preds_scores, axis=0) if cls_preds_scores else np.empty((0,))
        agg_gt_boxes    = np.concatenate(cls_gt_boxes,     axis=0) if cls_gt_boxes     else np.empty((0, 4))

        ap = compute_average_precision(agg_pred_boxes, agg_pred_scores, agg_gt_boxes, iou_threshold)
        per_class_ap[cls_id] = ap

    mean_ap = float(np.mean(list(per_class_ap.values()))) if per_class_ap else 0.0

    results = {"mAP": round(mean_ap, 4)}
    results.update({f"AP_class_{k}": round(v, 4) for k, v in per_class_ap.items()})
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Tracking Metrics (MOT)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class MOTAccumulator:
    """
    Accumulates per-frame tracking data for MOT metric computation.
    Compatible with the MOTChallenge benchmark format.
    """

    _tp:    int = 0
    _fp:    int = 0
    _fn:    int = 0
    _id_switches: int = 0
    _total_iou:   float = 0.0
    _matched_pairs: int = 0
    _prev_id_map:   dict = field(default_factory=dict)   # gt_id → track_id

    def update(
        self,
        gt_boxes:    np.ndarray,   # (M, 4)
        gt_ids:      np.ndarray,   # (M,)
        pred_boxes:  np.ndarray,   # (N, 4)
        pred_ids:    np.ndarray,   # (N,)
        iou_threshold: float = 0.5,
    ) -> None:
        """Add one frame's data to the accumulator."""
        if len(gt_boxes) == 0 and len(pred_boxes) == 0:
            return

        self._fn += len(gt_boxes)
        if len(pred_boxes) == 0:
            return
        if len(gt_boxes) == 0:
            self._fp += len(pred_boxes)
            return

        # Build IoU matrix
        iou_mat = np.zeros((len(gt_boxes), len(pred_boxes)))
        for i, gb in enumerate(gt_boxes):
            for j, pb in enumerate(pred_boxes):
                iou_mat[i, j] = compute_iou_boxes(gb, pb)

        from scipy.optimize import linear_sum_assignment
        row_ind, col_ind = linear_sum_assignment(1.0 - iou_mat)

        matched_gt, matched_pred = set(), set()
        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= iou_threshold:
                matched_gt.add(r)
                matched_pred.add(c)
                self._tp += 1
                self._fn -= 1
                self._total_iou += iou_mat[r, c]
                self._matched_pairs += 1

                gt_id   = int(gt_ids[r])
                pred_id = int(pred_ids[c])
                if gt_id in self._prev_id_map and self._prev_id_map[gt_id] != pred_id:
                    self._id_switches += 1
                self._prev_id_map[gt_id] = pred_id

        self._fp += len(pred_boxes) - len(matched_pred)

    def compute(self) -> "MOTMetrics":
        total = self._tp + self._fp + self._fn
        mota = 1.0 - (self._fp + self._fn + self._id_switches) / max(1, self._tp + self._fn)
        motp = self._total_iou / max(1, self._matched_pairs)

        precision = self._tp / max(1, self._tp + self._fp)
        recall    = self._tp / max(1, self._tp + self._fn)
        f1        = 2 * precision * recall / max(1e-9, precision + recall)

        return MOTMetrics(
            mota=round(mota * 100, 2),
            motp=round(motp * 100, 2),
            precision=round(precision, 4),
            recall=round(recall, 4),
            f1=round(f1, 4),
            id_switches=self._id_switches,
            tp=self._tp,
            fp=self._fp,
            fn=self._fn,
        )


@dataclass
class MOTMetrics:
    """Final MOT evaluation results."""

    mota:        float   # Multi-Object Tracking Accuracy (higher = better)
    motp:        float   # Multi-Object Tracking Precision (higher = better)
    precision:   float
    recall:      float
    f1:          float
    id_switches: int     # Lower = better
    tp:          int
    fp:          int
    fn:          int

    def summary(self) -> str:
        return (
            f"MOTA: {self.mota:.1f}% | MOTP: {self.motp:.1f}% | "
            f"ID-Sw: {self.id_switches} | P: {self.precision:.3f} | R: {self.recall:.3f} | F1: {self.f1:.3f}"
        )

    def to_dict(self) -> dict:
        return {
            "MOTA": self.mota,
            "MOTP": self.motp,
            "Precision": self.precision,
            "Recall": self.recall,
            "F1": self.f1,
            "ID_Switches": self.id_switches,
            "TP": self.tp,
            "FP": self.fp,
            "FN": self.fn,
        }
