"""""""""Privacy Entity Recognizer with Iterative RAG (IRAG)."""

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

from promptppm.config import PipelineConfig
from promptppm.recognition.generation import (
    OllamaClient, RAGGenerator, TopicDetector, parse_entity_json,
)
from promptppm.recognition.retrieval import EmbeddingRetriever

logger = logging.getLogger(__name__)


def format_examples(similar: List[Dict[str, Any]]) -> str:
    buf = []
    for p in similar:
        result = p["result"]
        if isinstance(result, (list, dict)):
            import json
            result = json.dumps(result, ensure_ascii=False)
        else:
            result = str(result)
        result = result.replace("{", "{{").replace("}", "}}")
        buf.append(f"Text: {p['text']}\nOutput: {result}")
    return "\n".join(buf)
    return "\n".join(buf)


class PrivacyEntityRecognizer:
    """Privacy entity identification module with IRAG support."""

    def __init__(
        self,
        config: PipelineConfig,
        retriever: Optional[EmbeddingRetriever] = None,
        llm_client: Optional[OllamaClient] = None,
    ):
        self._config = config
        self._retriever = retriever or EmbeddingRetriever(config)
        self._llm = llm_client or OllamaClient(
            config.model.ollama_base_url, config.model.request_timeout
        )
        self._rag = RAGGenerator(self._llm)
        self._topic_detector = TopicDetector(self._llm)
        self._iteration_cache: List[Dict[str, Any]] = []

    def load_data(self, data_path: Optional[str] = None) -> None:
        path = data_path or self._config.data.fine_tune_data
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._retriever.load_index(data)
        logger.info("Loaded %d entries from %s", len(data), path)

    def recognize(
        self,
        text: str,
        topic: str = "",
        use_iterative_rag: bool = True,
        model_name: Optional[str] = None,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        model_name = model_name or self._config.model.recognition_model

        if not topic:
            topic = self._topic_detector.detect(text, model_name)
            logger.info("Detected topic: %s", topic)

        if use_iterative_rag:
            return self._recognize_iterative(text, topic, model_name)
        return self._recognize_single(text, topic, model_name)

    def _recognize_single(self, text: str, topic: str, model: str) -> Tuple[str, List[Dict[str, Any]]]:
        similar = self._retriever.retrieve(text, topic=topic)
        examples = format_examples(similar)
        response = self._rag.generate(text, examples, model)
        entities = parse_entity_json(response) if response else []
        return topic, entities or []

    def _recognize_iterative(self, text: str, topic: str, model: str) -> Tuple[str, List[Dict[str, Any]]]:
        max_iter = self._config.retrieval.max_iterations
        verify_interval = self._config.retrieval.batch_verify_interval

        # First pass
        similar = self._retriever.retrieve(text, topic=topic)
        examples = format_examples(similar)
        response = self._rag.generate(text, examples, model)
        entities = parse_entity_json(response) if response else []
        prev_response = response or ""

        # Update cache from first retrieval
        self._update_cache(similar)

        # Iterative refinement
        for iteration in range(1, max_iter):
            combined = f"passage:{text} result:{prev_response}"

            # Attempt speculative retrieval from cache
            cache_hit = self._speculate_from_cache()
            if cache_hit:
                examples = format_examples(self._iteration_cache[:self._config.retrieval.top_n])
                prompt_text = text
            else:
                similar = self._retriever.retrieve(combined, topic=topic)
                self._update_cache(similar)
                examples = format_examples(similar)
                prompt_text = text

            response = self._rag.generate(prompt_text, examples, model)
            if response:
                parsed = parse_entity_json(response)
                if parsed and len(parsed) > len(entities):
                    entities = parsed
                prev_response = response

            # Batch verification
            if iteration % verify_interval == 0:
                self._batch_verify(combined, topic, model)

        return topic, entities

    def _speculate_from_cache(self) -> bool:
        return len(self._iteration_cache) > 0

    def _batch_verify(self, combined: str, topic: str, model: str) -> None:
        fresh = self._retriever.retrieve(combined, topic=topic)
        if not fresh or not self._iteration_cache:
            return
        mismatch = None
        for i, (c, f) in enumerate(zip(self._iteration_cache[:len(fresh)], fresh)):
            if c.get("index") != f.get("index"):
                mismatch = i
                break
        if mismatch is not None:
            logger.info("Batch verification mismatch at %d; rolling back cache", mismatch)
            self._update_cache(fresh)

    def _update_cache(self, similar: List[Dict[str, Any]]) -> None:
        if not similar or not self._retriever.passage_dict:
            return
        adj = self._config.retrieval.cache_adjacent_size
        full = self._retriever.passage_dict
        self._iteration_cache = []
        for item in similar:
            idx = item.get("index", 0)
            for off in range(-adj, adj + 1):
                target = idx + off
                if 0 <= target < len(full):
                    self._iteration_cache.append(full[target])
        seen = set()
        deduped = []
        for e in self._iteration_cache:
            if e.get("index") not in seen:
                seen.add(e.get("index"))
                deduped.append(e)
        self._iteration_cache = deduped[:50]

