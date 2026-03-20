"""
ByteTrack Multi-Object Tracker
================================
High-performance multi-object tracker using ByteTrack algorithm.
Processes both high and low confidence detections to minimize ID switches,
critical for uninterrupted industrial tracking on conveyor systems.

Reference: ByteTrack — Multi-Object Tracking by Associating Every Detection Box
           (Zhang et al., ECCV 2022)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from .kalman_filter import KalmanBoxTracker

logger = logging.getLogger(__name__)


@dataclass
class TrackedObject:
    """Represents a tracked object across frames."""

    track_id: int
    bbox: np.ndarray          # xyxy format
    score: float
    class_id: int
    class_name: str
    age: int = 1              # Frames since first detection
    hits: int = 1             # Consecutive frame hits
    hit_streak: int = 1       # Current consecutive hit streak
    time_since_update: int = 0
    state: str = "tentative"  # tentative | confirmed | lost

    @property
    def is_confirmed(self) -> bool:
        return self.state == "confirmed"

    @property
    def center(self) -> tuple[float, float]:
        return (
            (self.bbox[0] + self.bbox[2]) / 2,
            (self.bbox[1] + self.bbox[3]) / 2,
        )

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "bbox": self.bbox.tolist(),
            "score": round(float(self.score), 4),
            "class_id": int(self.class_id),
            "class_name": self.class_name,
            "state": self.state,
            "age": self.age,
        }


class ByteTracker:
    """
    ByteTrack implementation for industrial multi-object tracking.

    Key design decisions:
    - Two-stage association: high-conf detections first, then low-conf
    - Kalman filter for motion prediction between frames
    - Hungarian algorithm for optimal assignment
    - Configurable track lifecycle (tentative → confirmed → lost)

    Args:
        max_age:        Max frames to keep a lost track before deletion.
        min_hits:       Min consecutive hits to confirm a track.
        iou_threshold:  IoU threshold for first-stage association.
        low_conf_iou:   IoU threshold for second-stage (low-conf) association.
        high_conf_thresh: Score threshold separating high/low detections.
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
        low_conf_iou: float = 0.2,
        high_conf_thresh: float = 0.6,
    ) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.low_conf_iou = low_conf_iou
        self.high_conf_thresh = high_conf_thresh

        self._active_tracks: list[_InternalTrack] = []
        self._frame_count: int = 0
        self._next_id: int = 1

        logger.info(
            "ByteTracker initialized | max_age=%d | min_hits=%d | iou=%.2f",
            max_age, min_hits, iou_threshold,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        boxes: np.ndarray,     # (N, 4) xyxy
        scores: np.ndarray,    # (N,)
        class_ids: np.ndarray, # (N,)
        class_names: list[str],
    ) -> list[TrackedObject]:
        """
        Process one frame of detections and return updated tracks.

        Args:
            boxes:      Detection bounding boxes in xyxy format.
            scores:     Detection confidence scores.
            class_ids:  Class indices for each detection.
            class_names: Full class name list.

        Returns:
            List of active TrackedObject instances (confirmed + tentative).
        """
        self._frame_count += 1

        # Predict new positions for all existing tracks
        for track in self._active_tracks:
            track.predict()

        # Split detections into high / low confidence
        high_mask = scores >= self.high_conf_thresh
        low_mask = ~high_mask

        det_high = _Detections(boxes[high_mask], scores[high_mask], class_ids[high_mask])
        det_low  = _Detections(boxes[low_mask],  scores[low_mask],  class_ids[low_mask])

        # Stage 1: Associate high-conf detections with all tracks
        unmatched_tracks, unmatched_high = self._associate(
            self._active_tracks, det_high, self.iou_threshold
        )

        # Stage 2: Associate low-conf detections with unmatched tracks
        remaining_tracks = [self._active_tracks[i] for i in unmatched_tracks]
        unmatched_tracks_2, _ = self._associate(
            remaining_tracks, det_low, self.low_conf_iou
        )

        # Update matched tracks, increment unmatched time_since_update
        lost_track_ids = {self._active_tracks[i].track_id for i in unmatched_tracks_2}
        for track in self._active_tracks:
            if track.track_id in lost_track_ids:
                track.mark_missed()

        # Initialise new tracks from high-conf unmatched detections
        for idx in unmatched_high:
            self._active_tracks.append(
                _InternalTrack(
                    track_id=self._next_id,
                    bbox=det_high.boxes[idx],
                    score=float(det_high.scores[idx]),
                    class_id=int(det_high.class_ids[idx]),
                )
            )
            self._next_id += 1

        # Prune stale tracks
        self._active_tracks = [
            t for t in self._active_tracks
            if t.time_since_update <= self.max_age
        ]

        # Build output: only return confirmed + fresh tentative tracks
        outputs: list[TrackedObject] = []
        for t in self._active_tracks:
            state = "confirmed" if t.hits >= self.min_hits else "tentative"
            outputs.append(
                TrackedObject(
                    track_id=t.track_id,
                    bbox=t.get_state(),
                    score=t.score,
                    class_id=t.class_id,
                    class_name=class_names[t.class_id] if t.class_id < len(class_names) else "unknown",
                    age=t.age,
                    hits=t.hits,
                    hit_streak=t.hit_streak,
                    time_since_update=t.time_since_update,
                    state=state,
                )
            )

        logger.debug(
            "Frame %d | active=%d | new=%d | lost=%d",
            self._frame_count, len(outputs), len(unmatched_high), len(lost_track_ids),
        )
        return outputs

    def reset(self) -> None:
        """Reset tracker state (call between sequences)."""
        self._active_tracks.clear()
        self._frame_count = 0
        self._next_id = 1

    @property
    def num_active_tracks(self) -> int:
        return len(self._active_tracks)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _associate(
        self,
        tracks: list["_InternalTrack"],
        detections: "_Detections",
        iou_thresh: float,
    ) -> tuple[list[int], list[int]]:
        """
        Hungarian assignment between tracks and detections using IoU cost.

        Returns:
            (unmatched_track_indices, unmatched_detection_indices)
        """
        if len(tracks) == 0:
            return [], list(range(len(detections)))
        if len(detections) == 0:
            return list(range(len(tracks))), []

        track_boxes = np.array([t.get_state() for t in tracks])
        iou_matrix = _batch_iou(track_boxes, detections.boxes)
        cost_matrix = 1.0 - iou_matrix

        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        unmatched_tracks = list(set(range(len(tracks))) - set(row_ind))
        unmatched_dets   = list(set(range(len(detections))) - set(col_ind))

        for r, c in zip(row_ind, col_ind):
            if iou_matrix[r, c] < iou_thresh:
                unmatched_tracks.append(r)
                unmatched_dets.append(c)
            else:
                tracks[r].update(detections.boxes[c], float(detections.scores[c]))

        return unmatched_tracks, unmatched_dets


# ------------------------------------------------------------------
# Internal helpers
# ------------------------------------------------------------------

@dataclass
class _Detections:
    boxes: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray

    def __len__(self) -> int:
        return len(self.boxes)


class _InternalTrack:
    """Kalman-filtered track state (internal use only)."""

    def __init__(self, track_id: int, bbox: np.ndarray, score: float, class_id: int) -> None:
        self.track_id = track_id
        self.score = score
        self.class_id = class_id
        self.kalman = KalmanBoxTracker(bbox)
        self.hits = 1
        self.hit_streak = 1
        self.age = 1
        self.time_since_update = 0

    def predict(self) -> np.ndarray:
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self.kalman.predict()

    def update(self, bbox: np.ndarray, score: float) -> None:
        self.score = score
        self.hits += 1
        self.hit_streak += 1
        self.time_since_update = 0
        self.kalman.update(bbox)

    def mark_missed(self) -> None:
        self.hit_streak = 0
        self.time_since_update += 1

    def get_state(self) -> np.ndarray:
        return self.kalman.get_state()


def _batch_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two sets of xyxy boxes. O(M*N)."""
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])

    inter_x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    inter_y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    inter_x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    inter_y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_area = np.maximum(0, inter_x2 - inter_x1) * np.maximum(0, inter_y2 - inter_y1)
    union_area = area_a[:, None] + area_b[None, :] - inter_area

    return np.where(union_area > 0, inter_area / union_area, 0.0)
