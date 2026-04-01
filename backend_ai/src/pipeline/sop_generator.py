"""
pipeline/sop_generator.py
==========================
Sends fused FrameEvent data to an LLM (OpenAI or local Ollama)
using the master SOP prompt to produce a structured Standard Operating Procedure.

Fixes from original:
  - Supports both OpenAI API and local Ollama endpoint
  - Proper event serialization with token limit management
  - Structured output parsing
  - Retry logic
"""

import json
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


MASTER_PROMPT = """You are a Technical SOP Writer. Your task is to turn raw AI vision events (detections of persons and objects) into a clear, professional Standard Operating Procedure (SOP).

CONTEXT: You are watching a video of someone making a BURGER.
INPUT: A JSON list of video frames, detected objects, and actions.

RULES:
1. Ignore "unknown" action labels; instead, INFER the action based on the detected objects and timestamps.
2. If you see 'donut' or 'sandwich', treat it as a 'burger' or 'bun'.
3. Use the 'vlm_descriptions' (LLaVA) text if it provides a natural language description of the scene; this is your most reliable source.
4. If you see a 'person' near 'food' or 'kitchen' objects, they are likely 'preparing' or 'assembling'.
5. Produce a numbered list of steps.
6. Each step must be clear and concise.

EXAMPLE BURGER SOP:
---
## Standard Operating Procedure: Burger Assembly
**Domain:** Food Preparation
**Total Steps:** 3

### Steps
1. **Prepare the Bun**
   - *Objects involved:* bun, plate
   - *Description:* Place the bottom bun on the assembly area.
2. **Add the Patty**
   - *Objects involved:* beef patty, spatula
   - *Description:* Use the spatula to place the cooked patty on the bun.
3. **Finish the Burger**
   - *Objects involved:* top bun, lettuce
   - *Description:* Place the lettuce and top bun to complete the burger.
---

FINAL DIRECTIVE:
Generate the Markdown SOP for the Burger Video below. Do NOT explain your logic. Do NOT describe the JSON format. ONLY generate the SOP."""


class SOPGenerator:
    """
    Sends FrameEvent list to an LLM and returns a formatted SOP.

    Usage:
        gen = SOPGenerator(provider="openai", model="gpt-4o-mini")
        sop = gen.generate(events)
    """

    def __init__(
        self,
        provider: str = "openai",           # "openai" | "local"
        model: str = "gpt-4o-mini",
        temperature: float = 0.1,
        max_tokens: int = 4000,
        local_endpoint: str = "http://localhost:11434/api/generate",
        local_model: str = "mistral",
        max_retries: int = 3,
    ):
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.local_endpoint = local_endpoint
        self.local_model = local_model
        self.max_retries = max_retries

    def generate(self, events: list[dict]) -> str:
        """
        Args:
            events: List of FrameEvent.to_dict() outputs.

        Returns:
            Formatted SOP markdown string.
        """
        # Trim events to avoid context overflow (keep most informative)
        trimmed = self._trim_events(events, max_chars=12000)
        events_json = json.dumps(trimmed, indent=2)
        user_message = f"{MASTER_PROMPT}\n\n---\n\n## INPUT EVENTS\n\n```json\n{events_json}\n```\n\n---\n\n## FINAL DIRECTIVE\n\nGenerate the formatted Markdown SOP now based on the events above. Do NOT describe the data format. Do NOT list the property names of the JSON. Only produce the Standard Operating Procedure."

        for attempt in range(1, self.max_retries + 1):
            try:
                if self.provider == "openai":
                    return self._call_openai(user_message)
                else:
                    return self._call_local(user_message)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "SOP generation attempt %d/%d failed: %s",
                    attempt, self.max_retries, exc
                )
                if attempt < self.max_retries:
                    time.sleep(2 ** attempt)  # Exponential backoff

        return "ERROR: SOP generation failed after all retries. Check logs."

    def _call_openai(self, user_message: str) -> str:
        try:
            import openai  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError("openai not installed. Run: pip install openai") from exc

        client = openai.OpenAI()  # Uses OPENAI_API_KEY env var
        response = client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": user_message}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content

    def _call_local(self, user_message: str) -> str:
        """Call a local Ollama-compatible LLM endpoint."""
        import requests  # noqa: PLC0415

        payload = {
            "model": self.local_model,
            "prompt": user_message,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        resp = requests.post(self.local_endpoint, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()

        # Ollama /api/generate response format
        return data.get("response", str(data))

    @staticmethod
    def _trim_events(events: list[dict], max_chars: int = 12000) -> list[dict]:
        """
        If the events JSON would exceed max_chars, remove low-priority fields
        and/or subsample events evenly to fit.
        """
        # First pass: strip raw logits to save space
        slim = []
        for e in events:
            s = dict(e)
            if "action" in s and isinstance(s["action"], dict):
                s["action"].pop("raw_logits", None)
            slim.append(s)

        serialized = json.dumps(slim)
        if len(serialized) <= max_chars:
            return slim

        # Second pass: subsample events evenly
        target_count = max(5, int(len(slim) * max_chars / len(serialized)))
        step = max(1, len(slim) // target_count)
        subsampled = slim[::step]
        logger.warning(
            "Event list trimmed from %d to %d to fit context window.",
            len(slim), len(subsampled)
        )
        return subsampled
