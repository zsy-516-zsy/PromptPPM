"""Response restoration module for PromptPPM."""

# Restores LLM response quality after privacy entity sanitization.

import logging
from typing import Dict, List, Optional

import requests

from promptppm.config import PipelineConfig
from promptppm.recognition.templates import RESTORATION_PROMPT

logger = logging.getLogger(__name__)


class ResponseRestorer:
    """Restores sanitized LLM responses to align with original prompt intent."""

    def __init__(self, config: PipelineConfig):
        self._base_url = config.model.ollama_base_url.rstrip("/")
        self._model = config.model.restoration_model
        self._timeout = config.model.request_timeout

    def restore(
        self,
        original_prompt: str,
        sanitized_prompt: str,
        sanitized_response: str,
        model_name: Optional[str] = None,
    ) -> str:
        model = model_name or self._model
        prompt = RESTORATION_PROMPT.format(
            original_prompt=original_prompt,
            sanitized_prompt=sanitized_prompt,
            sanitized_response=sanitized_response,
        )
        result = self._call_llm(prompt, model)
        return result or sanitized_response

    def restore_batch(self, items: List[Dict[str, str]]) -> List[str]:
        results = []
        for item in items:
            r = self.restore(
                item["original_prompt"],
                item["sanitized_prompt"],
                item["sanitized_response"],
            )
            results.append(r)
        return results

    def _call_llm(self, prompt: str, model: str) -> Optional[str]:
        data = {"model": model, "prompt": prompt, "stream": False}
        try:
            resp = requests.post(
                f"{self._base_url}/api/generate",
                json=data, timeout=self._timeout,
            )
            resp.raise_for_status()
            return resp.json().get("response", "")
        except requests.RequestException as e:
            logger.error("Restoration call failed: %s", e)
            return None
