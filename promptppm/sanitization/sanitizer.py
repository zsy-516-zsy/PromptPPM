"""""""""Privacy entity sanitization via differential privacy."""

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import torch

from promptppm.config import PipelineConfig
from promptppm.sanitization.scorer import (
    exponential_mechanism,
    hybrid_score,
    normalize,
    scale_sensitivity,
    sensitivity,
)
from promptppm.sanitization.models import (
    calculate_perplexity,
    load_mlm,
    load_ppl_model,
    predict_mlm,
    tfidf_similarity,
)

MASK = "[MASK]"
SEP = "[SEP]"
logger = logging.getLogger(__name__)


class PrivacySanitizer:
    """Sanitizes privacy entities in prompts using DP and MLM."""

    def __init__(self, config: PipelineConfig):
        self._config = config
        if config.device == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = config.device if torch.cuda.is_available() else "cpu"
        self._mlm_tok = self._mlm_model = None
        self._ppl_tok = self._ppl_model = None
        self._global_max = 1.0
        self._global_min = 0.0

    def set_global_scores(self, max_s: float, min_s: float):
        self._global_max = max(max_s, 1.0)
        self._global_min = min(min_s, 0.0)

    def sanitize(self, text: str, entities: List[Dict[str, Any]], epsilon: Optional[float] = None) -> Tuple[str, Dict[str, str]]:
        eps = epsilon if epsilon is not None else self._config.sanitization.epsilon
        san = self._config.sanitization

        self._ensure_mlm()
        self._ensure_ppl()

        sanitized = text
        used: set = set()
        replacements: Dict[str, str] = {}

        for item in entities:
            entity = item.get("privacy entity", "")
            if not entity or entity not in sanitized:
                continue

            norm = normalize(
                float(item.get("score", 0.5)),
                self._global_max, self._global_min,
            )
            masked = sanitized.replace(entity, MASK, -1)
            ctx = masked + SEP + text

            candidates = predict_mlm(
                self._mlm_model, self._mlm_tok, ctx,
                top_k=san.candidate_top_k,
                temperature=self._config.model.mlm_temperature,
                max_length=self._config.model.mlm_max_length,
                device=self._device,
            )

            scored = []
            for word, prob in candidates:
                predicted = ctx.replace(MASK, word, -1)
                sim = tfidf_similarity(entity, word)
                ppl = calculate_perplexity(
                    predicted, self._ppl_model, self._ppl_tok,
                    self._config.model.ppl_max_length, self._device,
                )
                score = hybrid_score(
                    prob, norm, sim, ppl,
                    san.weight_prob, san.weight_privacy, san.weight_perplexity,
                )
                scored.append((word, score))

            scored.sort(key=lambda x: -x[1])
            sens = sensitivity([s for _, s in scored])
            adjusted = scale_sensitivity(scored, sens)
            filtered = [(w, s) for w, s in adjusted if w not in used] or adjusted

            chosen, _ = exponential_mechanism(eps, filtered)
            replacements[entity] = chosen
            used.add(chosen)
            sanitized = sanitized.replace(entity, chosen, 1)

        return sanitized, replacements

    def _ensure_mlm(self):
        if self._mlm_model is None:
            self._mlm_tok, self._mlm_model = load_mlm(
                self._config.model.mlm_model, self._device
            )

    def _ensure_ppl(self):
        if self._ppl_model is None:
            self._ppl_tok, self._ppl_model = load_ppl_model(
                self._config.model.ppl_model, self._device
            )
