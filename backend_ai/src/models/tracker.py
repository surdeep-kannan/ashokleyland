"""
models/tracker.py
==================
ByteTrack-based multi-object tracker using the `supervision` library.
Assigns consistent object_id values across frames so the Fusion Engine
can detect when the *same* object reappears and avoid duplicate steps.
"""

import logging
from typing import Any

import numpy as np

from .object_detector import DetectedObject

logger = logging.getLogger(__name__)


class ObjectTracker:
    """
    Wraps ByteTrack (via supervision) to maintain consistent IDs.

    Usage:
        tracker = ObjectTracker()
        # Call update() for each frame with its DetectedObject list.
        tracked = tracker.update(objects, frame_shape)
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_threshold: float = 0.3,
    ):
        self._max_age = max_age
        self._min_hits = min_hits
        self._iou_threshold = iou_threshold
        self._tracker = None
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        try:
            import supervision as sv  # noqa: PLC0415

            self._tracker = sv.ByteTrack(
                track_activation_threshold=0.25,
                lost_track_buffer=self._max_age,
                minimum_matching_threshold=self._iou_threshold,
                minimum_consecutive_frames=self._min_hits,
            )
            self._loaded = True
            logger.info("ByteTrack tracker initialized.")
        except ImportError:
            logger.warning(
                "supervision not installed. Tracking disabled. "
                "Run: pip install supervision"
            )
            self._loaded = True  # Skip gracefully

    def update(
        self,
        objects: list[DetectedObject],
        frame_shape: tuple[int, int],  # (height, width)
    ) -> list[DetectedObject]:
        """
        Assign tracking IDs to detected objects.

        Modifies object_id in-place and returns the same list
        (with IDs filled in where tracking succeeded).
        """
        self._load()

        if self._tracker is None or not objects:
            # No tracker or no objects — assign sequential IDs
            for i, obj in enumerate(objects):
                if obj.object_id is None:
                    obj.object_id = i
            return objects

        try:
            import supervision as sv  # noqa: PLC0415

            # Build supervision Detections
            xyxy = np.array([o.bbox for o in objects], dtype=np.float32)
            confs = np.array([o.confidence for o in objects], dtype=np.float32)
            class_ids = np.zeros(len(objects), dtype=int)  # simplified

            detections = sv.Detections(
                xyxy=xyxy,
                confidence=confs,
                class_id=class_ids,
            )

            tracked = self._tracker.update_with_detections(detections)

            # Map tracked IDs back to DetectedObject list
            if len(tracked) == len(objects):
                for i, obj in enumerate(objects):
                    obj.object_id = int(tracked.tracker_id[i]) if tracked.tracker_id is not None else i
            else:
                # Count mismatch — fall back to sequential IDs
                for i, obj in enumerate(objects):
                    obj.object_id = i

        except Exception as exc:  # noqa: BLE001
            logger.warning("Tracker update failed (%s). Using sequential IDs.", exc)
            for i, obj in enumerate(objects):
                obj.object_id = i

        return objects
