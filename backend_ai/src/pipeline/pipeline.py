"""
pipeline/pipeline.py
=====================
Main orchestrator. Runs the full video → SOP pipeline.
Now supports chunked processing via process_video().
Memory-efficient 3-pass processing (YOLO -> VideoMAE -> VLMs).
"""

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from .frame_extractor import extract_frames
from .fusion_engine import FusionEngine, FrameEvent
from .sop_generator import SOPGenerator
from ..models.object_detector import ObjectDetector
from ..models.tracker import ObjectTracker
from ..models.action_recognizer import ActionRecognizer
from ..models.vlm import LLaVADescriber, InstructBLIPDescriber
from ..models.hand_detector import HandDetector

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    sop_text: str
    events: list[dict]
    metadata: dict[str, Any]
    output_dir: str


class VideoSOPPipeline:
    """
    Full video-to-SOP pipeline.
    """

    def __init__(
        self,
        # Frame extraction
        fps: int = 2,
        max_frames: int = 500,
        scene_change_threshold: float = 0.30,
        # Object detection
        yolo_weights: str = "yolov8n.pt",
        yolo_device: str = "cpu",
        conf_threshold: float = 0.75,
        # Hand detection (Stage 2)
        # Primary:   MediaPipe  — pip install mediapipe>=0.10.0
        #            https://github.com/google-ai-edge/mediapipe
        # Secondary: 100DOH     — git clone https://github.com/ddshan/hand_object_detector
        #            Set env var HAND_OBJECT_DETECTOR_PATH to repo root after cloning.
        hand_model_path: str = "",         # path to hand_landmarker.task (MediaPipe)
        hand_num_hands: int = 4,
        hand_min_confidence: float = 0.20,
        hand_use_100doh: bool = True,       # enable 100DOH fallback if installed
        hand_use_motion_fallback: bool = True,
        # Tracking
        tracker_max_age: int = 30,
        # Action recognition
        videomae_checkpoint: str = "MCG-NJU/videomae-base",
        clip_len: int = 16,
        action_device: str = "cpu",
        # VLMs
        llava_enabled: bool = True,
        llava_mode: str = "api",
        llava_endpoint: str = "http://localhost:11434/api/generate",
        llava_model: str = "llava:7b",
        llava_timeout: int = 120,
        instructblip_enabled: bool = False,
        instructblip_checkpoint: str = "Salesforce/instructblip-vicuna-7b",
        vlm_device: str = "cpu",
        # LLM / SOP
        llm_provider: str = "openai",
        llm_model: str = "gpt-4o-mini",
        llm_temperature: float = 0.1,
        local_llm_endpoint: str = "http://localhost:11434/api/chat",
        local_llm_model: str = "mixtral",
        # Output
        output_dir: str = "./output",
        save_intermediate: bool = True,
    ):
        self.fps = fps
        self.max_frames = max_frames
        self.scene_change_threshold = scene_change_threshold
        self.output_dir = Path(output_dir)
        self.save_intermediate = save_intermediate

        # Instantiate components (models load lazily on first used, or in __init__)
        self.detector = ObjectDetector(
            weights=yolo_weights,
            conf_threshold=conf_threshold,
            device=yolo_device,
        )
        self.tracker = ObjectTracker(max_age=tracker_max_age)

        # Stage 2: Hand Detection
        # MediaPipe (primary) + 100DOH (fallback) + motion proxy (last resort)
        self.hand_detector = HandDetector(
            num_hands=hand_num_hands,
            min_detection_confidence=hand_min_confidence,
            model_asset_path=hand_model_path,
            use_100doh=hand_use_100doh,
            use_motion_fallback=hand_use_motion_fallback,
        )

        self.action_recognizer = ActionRecognizer(
            checkpoint=videomae_checkpoint,
            clip_len=clip_len,
            device=action_device,
            conf_threshold=0.70,
        )

        self.llava = LLaVADescriber(
            mode=llava_mode,
            api_endpoint=llava_endpoint,
            model_name=llava_model,
            timeout=llava_timeout,
            device=vlm_device,
        ) if llava_enabled else None

        self.instructblip = InstructBLIPDescriber(
            checkpoint=instructblip_checkpoint,
            device=vlm_device,
        ) if instructblip_enabled else None

        self.fusion = FusionEngine(
            conf_threshold=conf_threshold,
            min_model_agreement=2,
        )
        self.sop_gen = SOPGenerator(
            provider=llm_provider,
            model=llm_model,
            temperature=llm_temperature,
            local_endpoint=local_llm_endpoint,
            local_model=local_llm_model,
        )

    @classmethod
    def from_config(cls, config_path: str) -> "VideoSOPPipeline":
        """Load pipeline from a YAML config file."""
        with open(config_path) as f:
            cfg = yaml.safe_load(f)

        p = cfg.get("pipeline", {})
        m = cfg.get("models", {})
        l = cfg.get("llm", {})
        o = cfg.get("output", {})

        return cls(
            fps=p.get("frame_extraction", {}).get("fps", 2),
            max_frames=p.get("frame_extraction", {}).get("max_frames", 500),
            scene_change_threshold=p.get("frame_extraction", {}).get("min_scene_change", 0.30),
            yolo_weights=m.get("yolo", {}).get("weights", "yolov8n.pt"),
            yolo_device=m.get("yolo", {}).get("device", "cpu"),
            conf_threshold=p.get("confidence", {}).get("object_detection", 0.75),
            videomae_checkpoint=m.get("videomae", {}).get("checkpoint", "MCG-NJU/videomae-base"),
            clip_len=m.get("videomae", {}).get("clip_len", 16),
            action_device=m.get("videomae", {}).get("device", "cpu"),
            llava_enabled=m.get("llava", {}).get("enabled", True),
            llava_mode=m.get("llava", {}).get("mode", "api"),
            llava_endpoint=m.get("llava", {}).get("api_endpoint", "http://localhost:11434/api/generate"),
            llava_model=m.get("llava", {}).get("model_name", "llava:7b"),
            llava_timeout=m.get("llava", {}).get("timeout", 120),
            instructblip_enabled=m.get("instructblip", {}).get("enabled", False),
            instructblip_checkpoint=m.get("instructblip", {}).get("checkpoint", "Salesforce/instructblip-vicuna-7b"),
            vlm_device=m.get("vlm", {}).get("device", "cpu"),
            llm_provider=l.get("provider", "openai"),
            llm_model=l.get("model", "gpt-4o-mini"),
            llm_temperature=l.get("temperature", 0.1),
            local_llm_endpoint=l.get("local", {}).get("endpoint", "http://localhost:11434/api/chat"),
            local_llm_model=l.get("local", {}).get("model", "mixtral"),
            output_dir=o.get("output_dir", "./output"),
            save_intermediate=o.get("save_intermediate", True),
        )

    def process_video(self, video_path: str, progress_callback=None) -> tuple[list[FrameEvent], int]:
        """
        Runs the extraction and multi-pass processing on a video.
        Returns the list of fused FrameEvents (NOT yet merged) and total frames extracted.
        """
        video_path = str(video_path)
        logger.info("[1/5] Extracting frames from %s...", Path(video_path).name)
        if progress_callback: progress_callback("Extracting frames...", 5)
        
        frames = extract_frames(
            video_path,
            fps=self.fps,
            max_frames=self.max_frames,
            scene_change_threshold=self.scene_change_threshold,
        )
        logger.info("  → %d frames extracted.", len(frames))

        if not frames:
            return [], 0

        # Pass A: YOLO Detection + Tracking
        logger.info("  → Pass A: Object Detection (YOLO + ByteTrack)")
        if progress_callback: progress_callback("Pass A: Object detection...", 15)
        objects_per_frame = []
        raw_frames = [f for _, _, f in frames]
        batch_detections = self.detector.detect_batch(raw_frames)
        for i, ((timestamp, frame_id, frame), objects) in enumerate(zip(frames, batch_detections)):
            h, w = frame.shape[:2]
            objects_per_frame.append(self.tracker.update(objects, frame_shape=(h, w)))

        # Pass A2: Hand Detection (Stage 2) — MediaPipe + 100DOH + motion
        logger.info("  → Pass A2: Hand Detection (MediaPipe / 100DOH / motion proxy)")
        if progress_callback: progress_callback("Pass A2: Hand detection...", 28)
        hands_per_frame = []
        for timestamp, frame_id, frame in frames:
            hands = self.hand_detector.detect(frame)
            hands_per_frame.append(hands)
        logger.info("  Hand detection: %d frames processed.", len(hands_per_frame))

        # Pass B: Action Recognition (VideoMAE)
        logger.info("  → Pass B: Action Recognition (VideoMAE)")
        if progress_callback: progress_callback("Pass B: Action recognition...", 40)
        action_results = []
        for i, (timestamp, frame_id, frame) in enumerate(frames):
            self.action_recognizer.add_frame(frame)
            action_results.append(self.action_recognizer.get_action())

        # Pass C: VLMs
        logger.info("  → Pass C: VLM Descriptions (LLaVA/InstructBLIP)")
        if progress_callback: progress_callback("Pass C: Vision-Language Models...", 60)
        vlm_results_per_frame = []
        for i, (timestamp, frame_id, frame) in enumerate(frames):
            vlm_results = []
            if self.llava:
                vlm_results.append(self.llava.describe(frame))
            if self.instructblip:
                vlm_results.append(self.instructblip.describe(frame))
            vlm_results_per_frame.append(vlm_results)

        # Pass D: Fusion (Stage 4 IoU association happens inside fuse())
        logger.info("  → Pass D: Data Fusion + IoU Association")
        if progress_callback: progress_callback("Fusing data...", 80)
        raw_events: list[FrameEvent] = []
        for i, (timestamp, frame_id, frame) in enumerate(frames):
            event = self.fusion.fuse(
                timestamp=timestamp,
                frame_id=frame_id,
                objects=objects_per_frame[i],
                action=action_results[i],
                vlm_results=vlm_results_per_frame[i],
                hands=hands_per_frame[i],   # Stage 2 → Stage 4 hand↔object binding
            )
            raw_events.append(event)

        return raw_events, len(frames)

    def run(self, video_path: str, progress_callback=None) -> PipelineResult:
        """
        Run the full pipeline on a video file.
        """
        start_time = time.time()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("=" * 60)
        logger.info("Starting Full Pipeline: %s", video_path)
        logger.info("=" * 60)

        raw_events, frames_extracted = self.process_video(video_path, progress_callback)
        
        # Merge
        logger.info("[3/5] Merging continuous steps...")
        if progress_callback: progress_callback("Merging steps...", 85)
        merged_events = self.fusion.merge_continuous(raw_events)

        # Generate SOP
        logger.info("[4/5] Generating SOP via LLM...")
        if progress_callback: progress_callback("Generating SOP markdown...", 90)
        sop_text = self.sop_gen.generate([e.to_dict() for e in merged_events])

        # Save outputs
        sop_path = self.output_dir / "sop_output.md"
        with open(sop_path, "w") as f:
            f.write(sop_text)
        
        if self.save_intermediate:
            events_path = self.output_dir / "events.json"
            with open(events_path, "w") as f:
                json.dump([e.to_dict() for e in merged_events], f, indent=2)

        elapsed = time.time() - start_time
        metadata = {
            "elapsed": round(elapsed, 2),
            "frames_extracted": frames_extracted,
            "steps_generated": len(merged_events),
        }
        
        logger.info("=" * 60)
        logger.info("Pipeline Complete in %.1fs", elapsed)
        logger.info("=" * 60)
        if progress_callback: progress_callback("SOP Generation Complete!", 100)

        return PipelineResult(
            sop_text=sop_text,
            events=[e.to_dict() for e in merged_events],
            metadata=metadata,
            output_dir=str(self.output_dir),
        )
