"""
models/vlm.py
==============
Vision-Language Model wrappers for LLaVA and InstructBLIP.

Fixes from original:
  - LLaVA: supports both Ollama local API and HuggingFace local loading
  - InstructBLIP: proper processor usage with prompt formatting
  - Both: base64 encoding for API calls, robust error handling
  - Both: returns structured VLMResult with confidence proxy
"""

import base64
import json
import logging
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class VLMResult:
    model: str
    description: str
    confidence_proxy: float   # Length/quality heuristic; not a real probability

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "description": self.description,
            "confidence_proxy": round(self.confidence_proxy, 3),
        }


def _encode_frame_base64(frame_bgr: np.ndarray, quality: int = 85) -> str:
    """Encode a BGR numpy frame to a base64 JPEG string."""
    _, buffer = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def _quality_score(text: str) -> float:
    """
    Heuristic proxy for description quality.
    Longer, more specific descriptions score higher (capped at 1.0).
    """
    words = len(text.split())
    return min(1.0, words / 60.0)


# ─────────────────────────────────────────────
# LLaVA
# ─────────────────────────────────────────────

class LLaVADescriber:
    """
    Calls LLaVA via:
      - Ollama local REST API (default, mode="api")
      - HuggingFace local model (mode="hf")

    Prompts are task-specific for SOP generation.
    """

    SOP_PROMPT = (
        "You are analyzing a video frame from a procedural workflow. "
        "Describe ONLY the physical action being performed, the specific objects involved, "
        "and the spatial relationship between them. "
        "Be precise and avoid speculation. "
        "Format: '<action> <object> [on/into/with] <target>'. "
        "Example: 'placing metal bracket onto base plate'."
    )

    def __init__(
        self,
        mode: str = "api",
        api_endpoint: str = "http://localhost:11434/api/generate",
        model_name: str = "llava",
        timeout: int = 30,
        device: str = "cpu",
    ):
        self.mode = mode
        self.api_endpoint = api_endpoint
        self.model_name = model_name
        self.timeout = timeout
        self.device = device
        self._hf_model = None
        self._hf_processor = None
        self._hf_loaded = False

    def describe(self, frame_bgr: np.ndarray) -> VLMResult:
        if self.mode == "api":
            return self._describe_via_api(frame_bgr)
        return self._describe_via_hf(frame_bgr)

    def _describe_via_api(self, frame_bgr: np.ndarray) -> VLMResult:
        """Call Ollama's local LLaVA endpoint."""
        import requests  # noqa: PLC0415

        b64 = _encode_frame_base64(frame_bgr)
        payload = {
            "model": self.model_name,
            "prompt": self.SOP_PROMPT,
            "images": [b64],
            "stream": False,
        }

        try:
            resp = requests.post(self.api_endpoint, json=payload, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            text = data.get("response", "").strip()
            return VLMResult(
                model="llava",
                description=text,
                confidence_proxy=_quality_score(text),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLaVA API call failed: %s", exc)
            return VLMResult(model="llava", description="", confidence_proxy=0.0)

    def _describe_via_hf(self, frame_bgr: np.ndarray) -> VLMResult:
        """Load LLaVA locally via HuggingFace (requires llava weights)."""
        if not self._hf_loaded:
            try:
                from transformers import LlavaForConditionalGeneration, AutoProcessor  # noqa: PLC0415
                import torch  # noqa: PLC0415

                self._hf_processor = AutoProcessor.from_pretrained("llava-hf/llava-1.5-7b-hf")
                self._hf_model = LlavaForConditionalGeneration.from_pretrained(
                    "llava-hf/llava-1.5-7b-hf",
                    torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                ).to(self.device)
                self._hf_loaded = True
                logger.info("LLaVA HF model loaded on %s", self.device)
            except Exception as exc:  # noqa: BLE001
                logger.error("LLaVA HF load failed: %s", exc)
                return VLMResult(model="llava", description="", confidence_proxy=0.0)

        try:
            import torch  # noqa: PLC0415
            from PIL import Image  # noqa: PLC0415

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)

            prompt_text = f"USER: <image>\n{self.SOP_PROMPT}\nASSISTANT:"
            inputs = self._hf_processor(prompt_text, pil_img, return_tensors="pt").to(self.device)

            with torch.no_grad():
                ids = self._hf_model.generate(**inputs, max_new_tokens=120)
            text = self._hf_processor.decode(ids[0], skip_special_tokens=True)
            text = text.split("ASSISTANT:")[-1].strip()

            return VLMResult(
                model="llava",
                description=text,
                confidence_proxy=_quality_score(text),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("LLaVA HF inference failed: %s", exc)
            return VLMResult(model="llava", description="", confidence_proxy=0.0)


# ─────────────────────────────────────────────
# InstructBLIP
# ─────────────────────────────────────────────

class InstructBLIPDescriber:
    """
    Calls InstructBLIP locally via HuggingFace Transformers.
    Uses an instruction-tuned prompt for SOP step identification.
    """

    SOP_PROMPT = (
        "Question: What specific step of a manufacturing or assembly process "
        "is being performed in this image? Name the action and the objects involved. "
        "Answer:"
    )

    def __init__(
        self,
        checkpoint: str = "Salesforce/instructblip-vicuna-7b",
        device: str = "cpu",
        max_new_tokens: int = 150,
    ):
        self.checkpoint = checkpoint
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._model = None
        self._processor = None
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        try:
            from transformers import InstructBlipProcessor, InstructBlipForConditionalGeneration  # noqa: PLC0415
            import torch  # noqa: PLC0415

            self._processor = InstructBlipProcessor.from_pretrained(self.checkpoint)
            self._model = InstructBlipForConditionalGeneration.from_pretrained(
                self.checkpoint,
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
            ).to(self.device)
            self._model.eval()
            self._loaded = True
            logger.info("InstructBLIP loaded: %s on %s", self.checkpoint, self.device)
        except ImportError as exc:
            raise ImportError(
                "transformers not installed. Run: pip install transformers"
            ) from exc

    def describe(self, frame_bgr: np.ndarray) -> VLMResult:
        self._load()

        try:
            import torch  # noqa: PLC0415
            from PIL import Image  # noqa: PLC0415

            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)

            inputs = self._processor(
                images=pil_img,
                text=self.SOP_PROMPT,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                ids = self._model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    num_beams=4,
                    early_stopping=True,
                )

            text = self._processor.decode(ids[0], skip_special_tokens=True).strip()
            return VLMResult(
                model="instructblip",
                description=text,
                confidence_proxy=_quality_score(text),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("InstructBLIP inference failed: %s", exc)
            return VLMResult(model="instructblip", description="", confidence_proxy=0.0)
