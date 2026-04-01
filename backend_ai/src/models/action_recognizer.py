"""
models/action_recognizer.py
============================
VideoMAE-based temporal action recognition.

Gap in original code fixed:
  - The original code passed a *single* frame to VideoMAE, which requires
    a CLIP (sequence of frames). This module maintains a rolling buffer
    and runs inference only when enough frames are available.
  - Returns both label and confidence score.
"""

import logging
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ActionResult:
    label: str
    confidence: float
    raw_logits: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 4),
        }


# Fallback label set when using the default VideoMAE checkpoint
# (trained on Kinetics-400). Replace with your custom labels if fine-tuned.
KINETICS_400_SUBSET = [
    "assembling", "carrying", "cutting", "drilling", "fastening",
    "folding", "grinding", "hammering", "inserting", "lifting",
    "mixing", "painting", "placing", "pressing", "pulling",
    "pushing", "screwing", "soldering", "tightening", "welding",
    "wrapping", "writing",
]


class ActionRecognizer:
    """
    Recognizes actions from a sliding window of video frames.

    Usage:
        recognizer = ActionRecognizer(clip_len=16)
        recognizer.add_frame(frame)          # call each extracted frame
        result = recognizer.get_action()     # returns None if buffer not full
    """

    def __init__(
        self,
        checkpoint: str = "MCG-NJU/videomae-base-finetuned-kinetics",
        clip_len: int = 16,
        device: str = "cpu",
        conf_threshold: float = 0.60,
    ):
        self.clip_len = clip_len
        self.conf_threshold = conf_threshold
        self._checkpoint = checkpoint
        self._device = device
        self._buffer: deque[np.ndarray] = deque(maxlen=clip_len)
        self._processor = None
        self._model = None
        self._id2label: dict[int, str] = {}
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        try:
            from transformers import (  # noqa: PLC0415
                VideoMAEForVideoClassification,
                VideoMAEImageProcessor,
            )
            import torch  # noqa: PLC0415

            self._processor = VideoMAEImageProcessor.from_pretrained(self._checkpoint)
            self._model = VideoMAEForVideoClassification.from_pretrained(
                self._checkpoint
            ).to(self._device)
            self._model.eval()

            # Build id→label mapping
            if hasattr(self._model.config, "id2label"):
                self._id2label = self._model.config.id2label
            else:
                self._id2label = {i: l for i, l in enumerate(KINETICS_400_SUBSET)}

            self._loaded = True
            logger.info("VideoMAE loaded: %s on %s", self._checkpoint, self._device)
        except ImportError as exc:
            raise ImportError(
                "transformers not installed. Run: pip install transformers"
            ) from exc

    def unload(self) -> None:
        """Free VRAM by deleting the model."""
        if self._loaded:
            import torch
            del self._model
            del self._processor
            self._model = None
            self._processor = None
            self._loaded = False
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("VideoMAE unloaded and VRAM freed.")

    def add_frame(self, frame_bgr: np.ndarray) -> None:
        """Push a single BGR frame into the rolling buffer."""
        import cv2  # noqa: PLC0415

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        self._buffer.append(rgb)

    def get_action(self) -> ActionResult | None:
        """
        Run inference if buffer is full.
        Returns ActionResult or None if not enough frames yet.
        """
        if len(self._buffer) < self.clip_len:
            return None

        self._load()

        try:
            import torch  # noqa: PLC0415
            import torch.nn.functional as F  # noqa: PLC0415

            clip = list(self._buffer)  # list of RGB np arrays
            inputs = self._processor(clip, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._model(**inputs)

            logits = outputs.logits[0]
            probs = F.softmax(logits, dim=-1)
            top_idx = int(probs.argmax())
            confidence = float(probs[top_idx])
            label = self._id2label.get(top_idx, f"class_{top_idx}")

            logger.debug(
                "  VideoMAE → %s (conf=%.3f)", label, confidence
            )

            if confidence < self.conf_threshold:
                return ActionResult(
                    label="unknown",
                    confidence=confidence,
                    raw_logits=logits.tolist(),
                )

            return ActionResult(
                label=label,
                confidence=confidence,
                raw_logits=logits.tolist(),
            )

        except Exception as exc:  # noqa: BLE001
            logger.warning("VideoMAE inference failed: %s", exc)
            return ActionResult(label="unknown", confidence=0.0)
