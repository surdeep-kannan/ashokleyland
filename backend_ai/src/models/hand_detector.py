"""
models/hand_detector.py
========================
Stage 2: Hand Detection

Primary:   MediaPipe HandLandmarker (Tasks API)
           pip install mediapipe>=0.10.0
           github.com/google-ai-edge/mediapipe

Secondary: 100DOH (100 Days of Hands) — ego-video trained detector.
           Best for assembly-line / POV cameras where hands grip objects.
           git clone https://github.com/ddshan/hand_object_detector
           weights: linked on Google Drive inside that repo's README.

HaGRID note: If you want to fine-tune YOLO specifically for hand detection
           (merging Stages 2+3 into one pass), use the HaGRID dataset:
           git clone https://github.com/hukenovs/hagrid
           Then call ObjectDetector.fine_tune() with a HaGRID data.yaml.

Selection logic:
  - If MediaPipe detects hands → use those results (fastest, most reliable
    in well-lit scenes).
  - If MediaPipe returns nothing AND 100DOH is enabled → fallback to 100DOH
    (better for gloved/occluded hands in ego-video).
  - If neither is available → motion-contour fallback (proxy for gloved hands).
"""

import logging
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ── 100DOH availability flag ───────────────────────────────────────────────────
# Set to True only after:
#   git clone https://github.com/ddshan/hand_object_detector
#   and downloading weights from Google Drive (see repo README)
#   and adding the repo root to sys.path
_100DOH_AVAILABLE = False
try:
    import sys
    import os
    # If user has cloned 100DOH, they should set HAND_OBJECT_DETECTOR_PATH env var
    _doh_path = os.environ.get("HAND_OBJECT_DETECTOR_PATH", "")
    if _doh_path and os.path.isdir(_doh_path):
        sys.path.insert(0, _doh_path)
        from demo import HandObjectDetector as _DOHDetector  # type: ignore
        _100DOH_AVAILABLE = True
        logger.info("100DOH hand-object detector loaded from: %s", _doh_path)
except Exception as _e:
    logger.debug("100DOH not available (%s). Using MediaPipe only.", _e)


@dataclass
class DetectedHand:
    """
    A single detected hand with its bounding box and the
    associated object it is holding (filled by IoU association pass).
    """
    hand_index: int                    # 0-based index for this frame
    bbox: list[float]                  # [x1, y1, x2, y2] in pixels
    confidence: float
    side: str = "unknown"              # "left" | "right" | "unknown"
    landmarks: list[list[float]] = field(default_factory=list)  # 21 (x,y) pairs
    held_object_label: str = ""        # filled by FusionEngine IoU pass
    held_object_conf: float = 0.0      # confidence of that held object
    source: str = "mediapipe"          # "mediapipe" | "100doh" | "motion"

    def to_dict(self) -> dict[str, Any]:
        return {
            "hand_index": self.hand_index,
            "bbox": [round(float(v), 1) for v in self.bbox],
            "confidence": round(self.confidence, 4),
            "side": self.side,
            "held_object_label": self.held_object_label,
            "held_object_conf": round(self.held_object_conf, 4),
            "source": self.source,
        }


class HandDetector:
    """
    Detects hands in a BGR frame. Uses:
      1. MediaPipe HandLandmarker (primary)
      2. 100DOH hand_object_detector (secondary, ego-video specialist)
      3. Motion-contour proxy (last resort for gloved hands)

    Usage:
        detector = HandDetector(use_100doh=True)
        hands = detector.detect(frame_bgr)
    """

    def __init__(
        self,
        # MediaPipe options
        num_hands: int = 4,
        min_detection_confidence: float = 0.20,
        model_asset_path: str = "",      # path to hand_landmarker.task file
        # 100DOH options
        use_100doh: bool = True,         # enable 100DOH fallback
        doh_confidence: float = 0.5,
        # Motion fallback options
        use_motion_fallback: bool = True,
        motion_min_area: int = 400,
    ):
        self.num_hands = num_hands
        self.min_detection_confidence = min_detection_confidence
        self.model_asset_path = model_asset_path
        self.use_100doh = use_100doh and _100DOH_AVAILABLE
        self.doh_confidence = doh_confidence
        self.use_motion_fallback = use_motion_fallback
        self.motion_min_area = motion_min_area

        self._mp_detector = None
        self._doh_detector = None
        self._prev_gray: np.ndarray | None = None

        self._load_mediapipe()
        if self.use_100doh:
            self._load_100doh()

    # ── Initializers ───────────────────────────────────────────────────────────

    def _load_mediapipe(self) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            import os
            asset_path = self.model_asset_path
            if not asset_path or not os.path.exists(asset_path):
                # Search common locations
                candidates = [
                    os.path.join(os.path.dirname(__file__), "..", "..", "hand_landmarker.task"),
                    os.path.join(os.path.dirname(__file__), "..", "..", "hand_landmarker_new.task"),
                    r"d:\ashok\sop-system\backend\python\hand_landmarker.task",
                    r"d:\ashok\sop-system\backend\python\hand_landmarker_new.task",
                ]
                for c in candidates:
                    if os.path.exists(c):
                        asset_path = os.path.abspath(c)
                        logger.info("Found hand_landmarker.task at: %s", asset_path)
                        break

            if asset_path and os.path.exists(asset_path):
                base_opts = mp_python.BaseOptions(model_asset_path=asset_path)
                opts = mp_vision.HandLandmarkerOptions(
                    base_options=base_opts,
                    num_hands=self.num_hands,
                    min_hand_detection_confidence=self.min_detection_confidence,
                )
                self._mp_detector = mp_vision.HandLandmarker.create_from_options(opts)
                self._mp = mp
                logger.info(
                    "MediaPipe HandLandmarker loaded (num_hands=%d, min_conf=%.2f)",
                    self.num_hands, self.min_detection_confidence
                )
            else:
                # Fallback: use legacy mediapipe Hands API (no .task file needed)
                self._mp = mp
                hands_mod = mp.solutions.hands
                self._mp_detector = hands_mod.Hands(
                    static_image_mode=False,
                    max_num_hands=self.num_hands,
                    min_detection_confidence=self.min_detection_confidence,
                )
                self._mp_legacy = True
                logger.info("MediaPipe Hands (legacy API) loaded.")
        except ImportError:
            logger.warning(
                "mediapipe not installed. Run: pip install mediapipe>=0.10.0  "
                "(https://github.com/google-ai-edge/mediapipe)"
            )
            self._mp_detector = None

    def _load_100doh(self) -> None:
        if not _100DOH_AVAILABLE:
            return
        try:
            self._doh_detector = _DOHDetector()
            logger.info("100DOH hand-object detector initialized.")
        except Exception as e:
            logger.warning("100DOH init failed: %s", e)
            self._doh_detector = None

    # ── Public API ─────────────────────────────────────────────────────────────

    def detect(self, frame_bgr: np.ndarray) -> list[DetectedHand]:
        """
        Detect hands in a single BGR frame.
        Returns list of DetectedHand objects.
        """
        hands: list[DetectedHand] = []

        # ── Stage 2a: MediaPipe (primary) ──────────────────────────────
        if self._mp_detector is not None:
            hands = self._detect_mediapipe(frame_bgr)

        # ── Stage 2b: 100DOH fallback (if MediaPipe found nothing) ─────
        if not hands and self.use_100doh and self._doh_detector is not None:
            hands = self._detect_100doh(frame_bgr)

        # ── Stage 2c: Motion proxy (last resort — gloved hands) ────────
        if not hands and self.use_motion_fallback:
            hands = self._detect_motion(frame_bgr)

        # Update motion state
        small = cv2.resize(frame_bgr, (320, 240))
        self._prev_gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        return hands

    def unload(self) -> None:
        """Free resources."""
        if self._mp_detector is not None:
            try:
                self._mp_detector.close()
            except Exception:
                pass
            self._mp_detector = None

    # ── Backend implementations ────────────────────────────────────────────────

    def _detect_mediapipe(self, frame_bgr: np.ndarray) -> list[DetectedHand]:
        """Run MediaPipe Tasks or legacy Hands API."""
        hands: list[DetectedHand] = []
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        try:
            is_legacy = getattr(self, "_mp_legacy", False)

            if is_legacy:
                # Legacy mediapipe.solutions.hands
                results = self._mp_detector.process(frame_rgb)
                landmark_sets = results.multi_hand_landmarks or []
                handedness_list = results.multi_handedness or []
                for i, lms in enumerate(landmark_sets):
                    xs = [lm.x * w for lm in lms.landmark]
                    ys = [lm.y * h for lm in lms.landmark]
                    x1, y1 = max(0, min(xs) - 20), max(0, min(ys) - 20)
                    x2, y2 = min(w, max(xs) + 20), min(h, max(ys) + 20)
                    side = "unknown"
                    if i < len(handedness_list):
                        side = handedness_list[i].classification[0].label.lower()
                    lm_pairs = [[lm.x * w, lm.y * h] for lm in lms.landmark]
                    hands.append(DetectedHand(
                        hand_index=i,
                        bbox=[x1, y1, x2, y2],
                        confidence=0.85,
                        side=side,
                        landmarks=lm_pairs,
                        source="mediapipe",
                    ))
            else:
                # Modern Tasks API
                mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=frame_rgb)
                result = self._mp_detector.detect(mp_image)
                for i, lms in enumerate(result.hand_landmarks):
                    xs = [lm.x * w for lm in lms]
                    ys = [lm.y * h for lm in lms]
                    x1, y1 = max(0, min(xs) - 20), max(0, min(ys) - 20)
                    x2, y2 = min(w, max(xs) + 20), min(h, max(ys) + 20)
                    side = "unknown"
                    if result.handedness and i < len(result.handedness):
                        side = result.handedness[i][0].display_name.lower()
                    lm_pairs = [[lm.x * w, lm.y * h] for lm in lms]
                    hands.append(DetectedHand(
                        hand_index=i,
                        bbox=[x1, y1, x2, y2],
                        confidence=0.99,
                        side=side,
                        landmarks=lm_pairs,
                        source="mediapipe",
                    ))
        except Exception as e:
            logger.debug("MediaPipe detection error: %s", e)

        return hands

    def _detect_100doh(self, frame_bgr: np.ndarray) -> list[DetectedHand]:
        """
        Run 100DOH hand_object_detector.
        Ego-video specialist — trained for assembly-line POV cameras.
        Install: git clone https://github.com/ddshan/hand_object_detector
        Weights:  download from Google Drive link in the repo README.
        """
        hands: list[DetectedHand] = []
        try:
            # 100DOH returns boxes in [x1,y1,x2,y2,score,hand_side] format
            boxes = self._doh_detector.detect(frame_bgr, thresh=self.doh_confidence)
            for i, box in enumerate(boxes):
                x1, y1, x2, y2, score = box[:5]
                side_id = int(box[5]) if len(box) > 5 else -1
                side = {0: "left", 1: "right"}.get(side_id, "unknown")
                hands.append(DetectedHand(
                    hand_index=i,
                    bbox=[float(x1), float(y1), float(x2), float(y2)],
                    confidence=float(score),
                    side=side,
                    source="100doh",
                ))
        except Exception as e:
            logger.debug("100DOH detection error: %s", e)
        return hands

    def _detect_motion(self, frame_bgr: np.ndarray) -> list[DetectedHand]:
        """
        Motion-contour proxy for gloved / occluded hands.
        Returns bounding boxes around the largest moving region.
        """
        if self._prev_gray is None:
            return []

        hands: list[DetectedHand] = []
        try:
            h, w = frame_bgr.shape[:2]
            small = cv2.resize(frame_bgr, (320, 240))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            diff = cv2.absdiff(gray, self._prev_gray)
            _, thresh = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return []
            # Take up to 2 largest moving regions
            contours = sorted(contours, key=cv2.contourArea, reverse=True)[:2]
            for i, cnt in enumerate(contours):
                if cv2.contourArea(cnt) < self.motion_min_area:
                    continue
                mx, my, mw, mh = cv2.boundingRect(cnt)
                sx, sy = w / 320, h / 240
                hands.append(DetectedHand(
                    hand_index=i,
                    bbox=[mx * sx, my * sy, (mx + mw) * sx, (my + mh) * sy],
                    confidence=0.60,
                    side="unknown",
                    source="motion",
                ))
        except Exception as e:
            logger.debug("Motion proxy error: %s", e)
        return hands
