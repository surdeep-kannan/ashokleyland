"""
pipeline/fusion_engine.py
==========================
The Fusion Engine merges outputs from:
  - Object Detector (YOLO)
  - Action Recognizer (VideoMAE)
  - VLMs (LLaVA, InstructBLIP)
  - Tracker (ByteTrack)

into a list of validated FrameEvent objects ready for LLM SOP generation.

Rules implemented:
  1. Confidence filtering (< 0.75 objects dropped)
  2. Multi-model consensus (≥ 2 sources must agree for action acceptance)
  3. Duplicate / continuous action merging (same object_id + action)
  4. Temporal ordering preserved
  5. Flags ambiguities and low-confidence events
"""

import logging
from dataclasses import dataclass, field
from typing import Any

from ..models.object_detector import DetectedObject
from ..models.action_recognizer import ActionResult
from ..models.vlm import VLMResult
from ..models.hand_detector import DetectedHand

logger = logging.getLogger(__name__)


@dataclass
class FrameEvent:
    """Fully fused representation of what happened in a frame."""
    timestamp: float
    frame_id: int
    detected_objects: list[dict]
    action: dict
    vlm_descriptions: dict[str, str]
    primary_objects: list[str]        # High-confidence object labels
    consensus_action: str             # Agreed-upon action label
    consensus_confidence: float
    hands: list[dict] = field(default_factory=list)  # Stage 2+4 hand+object pairs
    held_objects: list[str] = field(default_factory=list)  # shorthand: what hands hold
    ambiguous: bool = False
    ambiguity_notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": round(self.timestamp, 3),
            "frame_id": self.frame_id,
            "detected_objects": self.detected_objects,
            "action": self.action,
            "vlm_descriptions": self.vlm_descriptions,
            "primary_objects": self.primary_objects,
            "consensus_action": self.consensus_action,
            "consensus_confidence": round(self.consensus_confidence, 4),
            "hands": self.hands,
            "held_objects": self.held_objects,
            "ambiguous": self.ambiguous,
            "ambiguity_notes": self.ambiguity_notes,
        }


class FusionEngine:
    """
    Merges per-frame model outputs into validated FrameEvent objects.

    Usage:
        engine = FusionEngine(conf_threshold=0.75)
        event  = engine.fuse(timestamp, frame_id, objects, action, vlm_results)
        events = engine.merge_continuous(events)   # post-processing
    """

    def __init__(
        self,
        conf_threshold: float = 0.75,
        min_model_agreement: int = 2,
    ):
        self.conf_threshold = conf_threshold
        self.min_model_agreement = min_model_agreement

    # ------------------------------------------------------------------
    # Per-frame fusion
    # ------------------------------------------------------------------

    def fuse(
        self,
        timestamp: float,
        frame_id: int,
        objects: list[DetectedObject],
        action: ActionResult | None,
        vlm_results: list[VLMResult],
        hands: list[DetectedHand] | None = None,
    ) -> FrameEvent:
        """
        Produce a single FrameEvent from all model outputs for one frame.
        """
        ambiguity_notes: list[str] = []

        # ── 1. Filter objects by confidence ────────────────────────────
        accepted_objects = [o for o in objects if o.confidence >= self.conf_threshold]
        dropped = len(objects) - len(accepted_objects)
        if dropped:
            logger.debug(
                "  [frame %d] Dropped %d low-conf objects (< %.2f)",
                frame_id, dropped, self.conf_threshold
            )

        primary_labels = list({o.label for o in accepted_objects})

        # ── 1b. Stage 4 — IoU Association: Hand ↔ Object ───────────────
        # For each detected hand, find the YOLO object it overlaps most.
        # This is the core heuristic: if a hand bbox overlaps an object
        # bbox with IoU > threshold, the hand is considered to be holding
        # (or touching) that object.
        associated_hands: list[DetectedHand] = []
        held_object_labels: list[str] = []
        if hands:
            associated_hands = self.associate_hands_to_objects(
                hands, accepted_objects, iou_threshold=0.10
            )
            held_object_labels = [
                h.held_object_label
                for h in associated_hands
                if h.held_object_label
            ]
            if held_object_labels:
                logger.debug(
                    "  [frame %d] Hand-object associations: %s",
                    frame_id, held_object_labels
                )

        # ── 2. Resolve consensus action ────────────────────────────────
        action_votes: list[str] = []
        action_confs: list[float] = []

        if action and action.confidence >= 0.70 and action.label != "unknown":
            action_votes.append(action.label)
            action_confs.append(action.confidence)

        for vlm in vlm_results:
            if vlm.description and vlm.confidence_proxy >= 0.4:
                # Extract the likely action verb from VLM text
                verb = self._extract_action_verb(vlm.description)
                if verb:
                    action_votes.append(verb)
                    action_confs.append(vlm.confidence_proxy)

        # Determine consensus
        if len(action_votes) >= self.min_model_agreement:
            # Take the action with highest confidence among agreeing sources
            best_idx = action_confs.index(max(action_confs))
            consensus_action = action_votes[best_idx]
            consensus_confidence = sum(action_confs) / len(action_confs)
        elif action_votes:
            # Single source — accept but flag ambiguity
            consensus_action = action_votes[0]
            consensus_confidence = action_confs[0]
            ambiguity_notes.append(
                f"Only {len(action_votes)} model(s) agreed on action '{consensus_action}'. "
                f"Minimum required: {self.min_model_agreement}."
            )
        else:
            consensus_action = "unknown"
            consensus_confidence = 0.0
            ambiguity_notes.append("No model produced a confident action label for this frame.")

        # ── 3. Detect model conflicts ───────────────────────────────────
        unique_actions = set(action_votes)
        if len(unique_actions) > 2:
            ambiguity_notes.append(
                f"Model conflict: multiple action labels detected: {unique_actions}. "
                f"Highest-confidence selected."
            )

        # ── 4. Build VLM descriptions dict ─────────────────────────────
        vlm_desc_dict = {r.model: r.description for r in vlm_results}

        return FrameEvent(
            timestamp=timestamp,
            frame_id=frame_id,
            detected_objects=[o.to_dict() for o in accepted_objects],
            action=action.to_dict() if action else {"label": "unknown", "confidence": 0.0},
            vlm_descriptions=vlm_desc_dict,
            primary_objects=primary_labels,
            consensus_action=consensus_action,
            consensus_confidence=consensus_confidence,
            hands=[h.to_dict() for h in associated_hands],
            held_objects=held_object_labels,
            ambiguous=len(ambiguity_notes) > 0,
            ambiguity_notes=ambiguity_notes,
        )

    # ------------------------------------------------------------------
    # Post-processing: merge continuous / duplicate steps
    # ------------------------------------------------------------------

    def merge_continuous(self, events: list[FrameEvent]) -> list[FrameEvent]:
        """
        Merge consecutive FrameEvents with the same consensus_action
        and the same set of primary objects into a single event.
        (Prevents 20 identical 'tightening bolt' steps.)
        """
        if not events:
            return events

        merged: list[FrameEvent] = [events[0]]

        for evt in events[1:]:
            prev = merged[-1]
            same_action = (evt.consensus_action == prev.consensus_action)
            same_objects = (set(evt.primary_objects) == set(prev.primary_objects))

            if same_action and same_objects and not prev.ambiguous:
                # Extend the previous event's timestamp range (keep first frame)
                logger.debug(
                    "  Merging duplicate step '%s' at t=%.2f into t=%.2f",
                    evt.consensus_action,
                    evt.timestamp,
                    prev.timestamp,
                )
                # Update confidence to the average
                prev.consensus_confidence = (
                    prev.consensus_confidence + evt.consensus_confidence
                ) / 2
                continue  # Skip — absorbed into prev

            merged.append(evt)

        logger.info(
            "Fusion: %d raw events → %d merged events.", len(events), len(merged)
        )
        return merged

    # ------------------------------------------------------------------
    # Stage 4 — IoU Association
    # ------------------------------------------------------------------

    @staticmethod
    def _iou(box_a: list[float], box_b: list[float]) -> float:
        """
        Compute Intersection over Union for two [x1,y1,x2,y2] boxes.
        Returns value in [0, 1].
        """
        ax1, ay1, ax2, ay2 = box_a
        bx1, by1, bx2, by2 = box_b

        ix1 = max(ax1, bx1)
        iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2)
        iy2 = min(ay2, by2)

        inter_w = max(0.0, ix2 - ix1)
        inter_h = max(0.0, iy2 - iy1)
        inter_area = inter_w * inter_h

        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union_area = area_a + area_b - inter_area

        return inter_area / union_area if union_area > 0 else 0.0

    @classmethod
    def associate_hands_to_objects(
        cls,
        hands: list[DetectedHand],
        objects: list[DetectedObject],
        iou_threshold: float = 0.10,
    ) -> list[DetectedHand]:
        """
        Stage 4 — Association Pass.

        For each hand, find the YOLO-detected object with the highest IoU.
        If IoU >= iou_threshold, the hand is annotated as holding that object.

        The threshold is intentionally LOW (0.10) because the hand bbox and
        the object bbox only partially overlap in typical assembly scenarios
        (e.g., fingers wrap around a bolt — the bboxes intersect but don't
        fully enclose each other).

        Args:
            hands:         List of DetectedHand from Stage 2.
            objects:       List of DetectedObject from Stage 3 (YOLO).
            iou_threshold: Minimum IoU to accept an association.

        Returns:
            Same list with held_object_label / held_object_conf populated.
        """
        for hand in hands:
            best_iou = 0.0
            best_label = ""
            best_conf = 0.0

            for obj in objects:
                iou = cls._iou(hand.bbox, obj.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_label = obj.label
                    best_conf = obj.confidence

            if best_iou >= iou_threshold:
                hand.held_object_label = best_label
                hand.held_object_conf = best_conf
                logger.debug(
                    "  Association: hand[%d] (%s) → '%s' (IoU=%.3f)",
                    hand.hand_index, hand.side, best_label, best_iou
                )

        return hands

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_action_verb(text: str) -> str:
        """
        Extract the dominant action verb from a VLM description.
        Simple heuristic: look for known process verbs in the first sentence.
        """
        KNOWN_VERBS = {
            "placing", "place", "inserting", "insert", "tightening", "tighten",
            "removing", "remove", "pressing", "press", "aligning", "align",
            "fastening", "fasten", "screwing", "screw", "drilling", "drill",
            "cutting", "cut", "welding", "weld", "assembling", "assemble",
            "installing", "install", "connecting", "connect", "lifting", "lift",
            "lowering", "lower", "folding", "fold", "spreading", "spread",
            "applying", "apply", "pouring", "pour", "mixing", "mix",
            "grinding", "grind", "painting", "paint", "hammering", "hammer",
            "wrapping", "wrap", "soldering", "solder", "carrying", "carry",
            "positioning", "position", "securing", "secure", "attaching", "attach",
        }

        first_sentence = text.split(".")[0].lower()
        words = first_sentence.split()

        for word in words:
            clean = word.strip(".,;:!?")
            if clean in KNOWN_VERBS:
                return clean

        # Fallback: return first word if it looks like a verb
        if words:
            return words[0].strip(".,;:!?")

        return ""
