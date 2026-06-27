"""""""""Model loading utilities for sanitization."""

import logging
from typing import Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForMaskedLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
)

logger = logging.getLogger(__name__)


def load_mlm(
    model_name: str = "google-bert/bert-base-multilingual-cased",
    device: str = "cuda",
) -> Tuple[PreTrainedTokenizer, PreTrainedModel]:
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    model = AutoModelForMaskedLM.from_pretrained(model_name, local_files_only=True)
    if device == "cuda" and torch.cuda.is_available():
        model = model.cuda()
    return tokenizer, model


def load_ppl_model(
    model_name: str = "EleutherAI/gpt-neo-125m",
    device: str = "cuda",
) -> Tuple[PreTrainedTokenizer, PreTrainedModel]:
    tokenizer = AutoTokenizer.from_pretrained(model_name, truncation=True, max_length=2048, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_name, local_files_only=True)
    if device == "cuda" and torch.cuda.is_available():
        model = model.to(device)
    return tokenizer, model


def predict_mlm(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    text: str,
    top_k: int = 10,
    temperature: float = 1.0,
    max_length: int = 512,
    device: str = "cuda",
):
    inputs = tokenizer(
        text, padding="max_length", max_length=max_length,
        truncation=True, return_tensors="pt",
    ).to(device)
    mask_pos = torch.where(inputs["input_ids"][0] == tokenizer.mask_token_id)[0]
    with torch.no_grad():
        logits = model(**inputs).logits.float()
    if temperature != 1.0:
        logits /= temperature
    results = []
    for idx in mask_pos:
        probs = torch.nn.functional.softmax(logits[0, idx], dim=-1)
        top_probs, top_ids = torch.topk(probs, k=top_k)
        for p, tid in zip(top_probs.cpu().tolist(), top_ids.cpu().tolist()):
            results.append((tokenizer.decode([tid]), p))
    return results


def calculate_perplexity(
    text: str,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    max_length: int = 2048,
    device: str = "cuda",
) -> float:
    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc.input_ids.to(device)
    if input_ids.size(1) > max_length:
        input_ids = input_ids[:, :max_length].long()
    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
    return torch.exp(outputs.loss).item()


def tfidf_similarity(text1: str, text2: str) -> float:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    if text1.strip() == text2.strip():
        return 1.0
    try:
        vec = TfidfVectorizer(min_df=1, stop_words=None, token_pattern=r"(?u)\b\w+\b")
        tfidf = vec.fit_transform([text1, text2])
        return max(0.0, min(1.0, cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]))
    except Exception:
        return 0.0



