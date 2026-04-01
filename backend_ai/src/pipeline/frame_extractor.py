"""
pipeline/frame_extractor.py
============================
Extracts frames from a video at a configurable FPS, with optional
scene-change-based keyframe detection to capture important transitions.
"""

import cv2
import numpy as np
import logging
from pathlib import Path
from typing import Generator

logger = logging.getLogger(__name__)


def extract_frames(
    video_path: str,
    fps: int = 2,
    max_frames: int = 500,
    scene_change_threshold: float = 0.30,
    include_keyframes: bool = True,
) -> list[tuple[float, int, np.ndarray]]:
    """
    Extract frames from a video file.

    Args:
        video_path:              Path to input video.
        fps:                     Target frames per second to sample.
        max_frames:              Hard cap on total frames extracted.
        scene_change_threshold:  Mean pixel-difference (0–1) to flag a
                                 scene change as a keyframe.
        include_keyframes:       Also include scene-change keyframes even
                                 if they fall between sampled intervals.

    Returns:
        List of (timestamp_seconds, frame_index, frame_bgr) tuples.
    """
    video_path = str(video_path)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    original_fps: float = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames: int = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_s: float = total_frames / original_fps

    logger.info(
        "Video: %s | %.1f s | %.1f fps | %d frames",
        Path(video_path).name,
        duration_s,
        original_fps,
        total_frames,
    )

    interval = max(1, int(original_fps / fps))
    extracted: list[tuple[float, int, np.ndarray]] = []
    prev_gray: np.ndarray | None = None
    frame_idx = 0

    while len(extracted) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        timestamp = frame_idx / original_fps
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Determine if this is a sampled frame
        is_sampled = (frame_idx % interval == 0)

        # Determine if this is a scene-change keyframe
        is_keyframe = False
        if include_keyframes and prev_gray is not None:
            diff = np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))) / 255.0
            is_keyframe = diff > scene_change_threshold

        if is_sampled or is_keyframe:
            extracted.append((timestamp, frame_idx, frame.copy()))
            logger.debug(
                "  [%s] t=%.2fs  frame=%d",
                "KEY" if is_keyframe else "SMP",
                timestamp,
                frame_idx,
            )

        prev_gray = gray
        frame_idx += 1

    cap.release()
    logger.info("Extracted %d frames total.", len(extracted))
    return extracted


def frame_stream(
    video_path: str,
    fps: int = 2,
) -> Generator[tuple[float, int, np.ndarray], None, None]:
    """
    Memory-efficient generator version of extract_frames.
    Yields (timestamp, frame_index, frame) one at a time.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    original_fps: float = cap.get(cv2.CAP_PROP_FPS) or 25.0
    interval = max(1, int(original_fps / fps))
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % interval == 0:
            yield (frame_idx / original_fps, frame_idx, frame)
        frame_idx += 1

    cap.release()
