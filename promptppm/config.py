"""Configuration management for PromptPPM."""

import os
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class ModelConfig:
    ollama_base_url: str = "http://{ollama_host}:11434"
    recognition_model: str = "{recognition_model}"
    restoration_model: str = "{restoration_model}"
    request_timeout: int = 120
    embedding_model: str = "SeanLee97/angle-roberta-wwm-base-zhnli-v1"
    embedding_batch_size: int = 64
    mlm_model: str = "google-bert/bert-base-multilingual-cased"
    mlm_max_length: int = 512
    mlm_temperature: float = 1.0
    ppl_model: str = "EleutherAI/gpt-neo-125m"
    ppl_max_length: int = 2048

@dataclass
class RetrievalConfig:
    top_n: int = 2
    max_iterations: int = 3
    speculation_stride: int = 3
    batch_verify_interval: int = 3
    cache_adjacent_size: int = 2
    use_iterative_rag: bool = True

@dataclass
class SanitizationConfig:
    epsilon: float = 1.0
    sensitivity_gamma: float = 1.0
    candidate_top_k: int = 10
    weight_prob: float = 1.0
    weight_privacy: float = 0.0
    weight_perplexity: float = 0.0

@dataclass
class DataConfig:
    fine_tune_data: str = ""
    output_dir: str = "outputs"
    # (data path should be set via load_recognition_data() or config.yaml)

@dataclass
class PipelineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    sanitization: SanitizationConfig = field(default_factory=SanitizationConfig)
    data: DataConfig = field(default_factory=DataConfig)
    device: str = "auto"
    seed: int = 42

def load_config(path: Optional[str] = None) -> PipelineConfig:
    cfg = PipelineConfig()
    if not path or not os.path.exists(path):
        return cfg
    try:
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        for section in ("model", "retrieval", "sanitization", "data"):
            if section in raw:
                target = getattr(cfg, section)
                for k, v in raw[section].items():
                    if hasattr(target, k):
                        setattr(target, k, v)
        if "device" in raw:
            cfg.device = raw["device"]
    except Exception as exc:
        print(f"Warning: config load failed ({exc}); using defaults.")
    return cfg




