"""
Unit Tests — Evaluation Metrics
=================================
Tests for IoU, precision/recall, mAP, and MOT metrics.
"""

import numpy as np
import pytest
from src.evaluation.metrics import (
    compute_iou_boxes,
    compute_iou_masks,
    compute_precision_recall,
    compute_average_precision,
    compute_map,
    MOTAccumulator,
)


class TestIoUBoxes:
    def test_perfect_overlap(self):
        box = np.array([0, 0, 10, 10], dtype=float)
        assert compute_iou_boxes(box, box) == pytest.approx(1.0)

    def test_no_overlap(self):
        a = np.array([0, 0, 5, 5], dtype=float)
        b = np.array([6, 6, 10, 10], dtype=float)
        assert compute_iou_boxes(a, b) == pytest.approx(0.0)

    def test_partial_overlap(self):
        a = np.array([0, 0, 4, 4], dtype=float)   # area = 16
        b = np.array([2, 2, 6, 6], dtype=float)   # area = 16, inter = 4
        iou = compute_iou_boxes(a, b)
        # inter = 2*2=4, union = 16+16-4=28
        assert iou == pytest.approx(4 / 28, abs=1e-5)

    def test_zero_area_box(self):
        a = np.array([0, 0, 0, 0], dtype=float)
        b = np.array([0, 0, 5, 5], dtype=float)
        assert compute_iou_boxes(a, b) == pytest.approx(0.0)


class TestIoUMasks:
    def test_identical_masks(self):
        mask = np.array([[1, 0], [0, 1]], dtype=bool)
        assert compute_iou_masks(mask, mask) == pytest.approx(1.0)

    def test_disjoint_masks(self):
        a = np.array([[1, 0], [0, 0]], dtype=bool)
        b = np.array([[0, 1], [0, 0]], dtype=bool)
        assert compute_iou_masks(a, b) == pytest.approx(0.0)

    def test_half_overlap(self):
        a = np.array([[1, 1, 0, 0]], dtype=bool)
        b = np.array([[0, 1, 1, 0]], dtype=bool)
        # inter=1, union=3
        assert compute_iou_masks(a, b) == pytest.approx(1 / 3, abs=1e-5)


class TestPrecisionRecall:
    def test_perfect_detection(self):
        boxes = np.array([[0, 0, 10, 10]], dtype=float)
        scores = np.array([0.9])
        gt = np.array([[0, 0, 10, 10]], dtype=float)
        p, r = compute_precision_recall(boxes, scores, gt, iou_threshold=0.5)
        assert p == pytest.approx(1.0)
        assert r == pytest.approx(1.0)

    def test_no_predictions(self):
        gt = np.array([[0, 0, 10, 10]], dtype=float)
        p, r = compute_precision_recall(
            np.empty((0, 4)), np.empty((0,)), gt, iou_threshold=0.5
        )
        assert p == pytest.approx(1.0)
        assert r == pytest.approx(0.0)

    def test_false_positive(self):
        pred = np.array([[50, 50, 60, 60]], dtype=float)  # no overlap with GT
        scores = np.array([0.9])
        gt = np.array([[0, 0, 10, 10]], dtype=float)
        p, r = compute_precision_recall(pred, scores, gt, iou_threshold=0.5)
        assert p == pytest.approx(0.0)
        assert r == pytest.approx(0.0)


class TestAveragePrecision:
    def test_single_tp(self):
        pred = np.array([[0, 0, 10, 10]], dtype=float)
        scores = np.array([0.9])
        gt = np.array([[0, 0, 10, 10]], dtype=float)
        ap = compute_average_precision(pred, scores, gt)
        assert ap == pytest.approx(1.0, abs=0.01)

    def test_empty_gt(self):
        pred = np.array([[0, 0, 10, 10]], dtype=float)
        scores = np.array([0.9])
        gt = np.empty((0, 4))
        ap = compute_average_precision(pred, scores, gt)
        assert ap == pytest.approx(0.0)


class TestMOTAccumulator:
    def test_perfect_tracking(self):
        acc = MOTAccumulator()
        gt_boxes  = np.array([[0, 0, 10, 10]], dtype=float)
        pred_boxes = np.array([[0, 0, 10, 10]], dtype=float)
        gt_ids    = np.array([1])
        pred_ids  = np.array([1])

        for _ in range(5):
            acc.update(gt_boxes, gt_ids, pred_boxes, pred_ids, iou_threshold=0.5)

        metrics = acc.compute()
        assert metrics.tp == 5
        assert metrics.fp == 0
        assert metrics.fn == 0
        assert metrics.id_switches == 0
        assert metrics.mota == pytest.approx(100.0)

    def test_id_switch_detected(self):
        acc = MOTAccumulator()
        gt_boxes  = np.array([[0, 0, 10, 10]], dtype=float)
        pred_boxes = np.array([[0, 0, 10, 10]], dtype=float)
        gt_ids = np.array([1])

        acc.update(gt_boxes, gt_ids, pred_boxes, np.array([1]))
        acc.update(gt_boxes, gt_ids, pred_boxes, np.array([2]))  # ID switch!

        metrics = acc.compute()
        assert metrics.id_switches == 1

    def test_false_negative(self):
        acc = MOTAccumulator()
        gt_boxes  = np.array([[0, 0, 10, 10]], dtype=float)
        pred_boxes = np.empty((0, 4))
        gt_ids = np.array([1])

        acc.update(gt_boxes, gt_ids, pred_boxes, np.empty((0,)))
        metrics = acc.compute()
        assert metrics.fn == 1
        assert metrics.tp == 0
