"""Embedding-based retrieval for finding similar examples."""

import logging
from typing import Any, Dict, List, Optional

import torch

from promptppm.config import PipelineConfig

logger = logging.getLogger(__name__)


class EmbeddingRetriever:
    """Retrieves similar examples using Transformer embeddings with topic filtering."""

    def __init__(self, config: PipelineConfig):
        self._config = config
        self._model = None
        self._tok = None
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._passage_dict: List[Dict[str, Any]] = []

    @property
    def model(self):
        if self._model is None:
            from transformers import AutoModel, AutoTokenizer
            cfg = self._config.model
            self._tok = AutoTokenizer.from_pretrained(cfg.embedding_model)
            self._model = AutoModel.from_pretrained(cfg.embedding_model).to(self._device)
            logger.info("Embedding model loaded: %s", cfg.embedding_model)
        return self._model

    def _encode(self, text: str) -> torch.Tensor:
        if self._tok is None:
            self.model
        inputs = self._tok(text, padding=True, truncation=True, max_length=512, return_tensors="pt").to(self._device)
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).cpu()

    def load_index(self, data: List[Dict[str, Any]]) -> None:
        self._passage_dict = []
        for i, item in enumerate(data):
            emb = self._encode(item["passage"])
            topic = (
                item.get("result", [{}])[0].get("topic", "")
                if item.get("result") else ""
            )
            self._passage_dict.append({
                "text": item["passage"],
                "index": i,
                "topic": topic,
                "result": item.get("result", []),
                "embeddings": emb,
            })
        logger.info("Index built: %d entries", len(self._passage_dict))

    def retrieve(self, query: str, topic: str = "", top_n: Optional[int] = None) -> List[Dict[str, Any]]:
        if not self._passage_dict:
            return []
        top_n = top_n or self._config.retrieval.top_n
        filtered = [p for p in self._passage_dict if p.get("topic") == topic] if topic else self._passage_dict
        if not filtered:
            filtered = self._passage_dict
        query_emb = self._encode(query)
        passage_embs = torch.stack([p["embeddings"] for p in filtered])
        sim = torch.cosine_similarity(query_emb.unsqueeze(0), passage_embs, dim=1)
        scores = sim.squeeze().tolist()
        if isinstance(scores, float):
            scores = [scores]
        indices = sorted(range(len(scores)), key=lambda x: scores[x], reverse=True)
        results = []
        for idx in indices[:top_n]:
            if idx >= len(filtered):
                break
            e = filtered[idx]
            results.append({"text": e["text"], "score": scores[idx], "index": e["index"], "result": e["result"], "topic": e.get("topic", "")})
        return results

    @property
    def passage_dict(self) -> List[Dict[str, Any]]:
        return self._passage_dict

