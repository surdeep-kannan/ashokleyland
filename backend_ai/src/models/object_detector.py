"""
models/object_detector.py
==========================
YOLOv8 wrapper with:
  - Confidence filtering (default 0.75)
  - NMS deduplication
  - Clean output schema compatible with the Fusion Engine
"""

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DetectedObject:
    label: str
    confidence: float
    bbox: list[float]           # [x1, y1, x2, y2]
    object_id: int | None = None  # Assigned by tracker later

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 1) for v in self.bbox],
            "object_id": self.object_id,
        }


class ObjectDetector:
    """
    Wraps YOLOv8 for per-frame object detection.

    Usage:
        detector = ObjectDetector(weights="yolov8n.pt", conf_threshold=0.75)
        objects  = detector.detect(frame_bgr)
    """

    def __init__(
        self,
        weights: str = "yolov8n.pt",
        conf_threshold: float = 0.75,
        device: str = "cpu",
        img_size: int = 640,
    ):
        self.conf_threshold = conf_threshold
        self._model = None
        self._weights = weights
        self._device = device
        self._img_size = img_size
        self._loaded = False

    def _load(self) -> None:
        """Lazy-load the YOLO model on first use."""
        if self._loaded:
            return
        try:
            from ultralytics import YOLO  # type: ignore # noqa: PLC0415
            self._model = YOLO(self._weights)
            assert self._model is not None
            self._model.to(self._device)
            self._loaded = True
            logger.info("YOLO loaded: %s on %s", self._weights, self._device)
        except ImportError as exc:
            raise ImportError(
                "ultralytics not installed. Run: pip install ultralytics"
            ) from exc

    def unload(self) -> None:
        """Free VRAM by deleting the model."""
        if self._loaded:
            import torch
            del self._model
            self._model = None
            self._loaded = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("YOLO unloaded and VRAM freed.")

    def detect_batch(self, frames: list[np.ndarray]) -> list[list["DetectedObject"]]:
        """
        Run inference on a list of frames in one batched call.
        Returns a list of DetectedObject lists — one per frame.
        """
        self._load()
        all_results = self._model(
            frames,
            imgsz=self._img_size,
            conf=self.conf_threshold,
            verbose=False,
            stream=True,
        )
        batch_objects: list[list[DetectedObject]] = []
        for i, results in enumerate(all_results):
            if (i + 1) % 5 == 0 or (i + 1) == len(frames):
                logger.info("    YOLO inference progress: frame %d/%d", i + 1, len(frames))
            objects: list[DetectedObject] = []
            assert self._model is not None
            for box in results.boxes:
                conf = float(box.conf)
                if conf < self.conf_threshold:
                    continue
                label = str(self._model.names[int(box.cls)])
                bbox = box.xyxy[0].tolist()
                objects.append(DetectedObject(label=label, confidence=conf, bbox=bbox))
            batch_objects.append(objects)
        logger.info("  YOLO batch → completed %d frames", len(batch_objects))
        return batch_objects

    def detect(self, frame: np.ndarray) -> list["DetectedObject"]:
        """
        Run inference on a single BGR frame.

        Returns list of DetectedObject filtered by conf_threshold.
        """
        self._load()

        results = self._model(
            frame,
            imgsz=self._img_size,
            conf=self.conf_threshold,
            verbose=False,
        )[0]

        objects: list[DetectedObject] = []
        for box in results.boxes:
            conf = float(box.conf)
            if conf < self.conf_threshold:
                continue  # Belt-and-suspenders guard

            label = self._model.names[int(box.cls)]
            bbox = box.xyxy[0].tolist()
            objects.append(DetectedObject(label=label, confidence=conf, bbox=bbox))

        logger.debug("  YOLO → %d objects (conf≥%.2f)", len(objects), self.conf_threshold)
        return objects

    # ------------------------------------------------------------------
    # Custom fine-tuning helper
    # ------------------------------------------------------------------
    @staticmethod
    def fine_tune(
        data_yaml: str,
        base_weights: str = "yolov8n.pt",
        epochs: int = 50,
        output_dir: str = "./runs/train",
    ) -> str:
        """
        Fine-tune YOLOv8 on a custom dataset.

        Args:
            data_yaml:    Path to your dataset YAML (Roboflow/custom format).
            base_weights: Starting checkpoint.
            epochs:       Training epochs.
            output_dir:   Where to save the trained weights.

        Returns:
            Path to best.pt weights file.

        Example data_yaml (dataset.yaml):
            path: ./dataset
            train: images/train
            val:   images/val
            names:
              0: bolt
              1: patty
              2: bun
        """
        from ultralytics import YOLO  # noqa: PLC0415

        model = YOLO(base_weights)
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            project=output_dir,
            name="custom_sop",
        )
        best = results.save_dir / "weights" / "best.pt"
        logger.info("Fine-tuning complete. Best weights: %s", best)
        return str(best)
