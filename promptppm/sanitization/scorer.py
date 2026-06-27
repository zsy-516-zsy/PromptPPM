"""""""""Scoring functions and exponential mechanism for DP sanitization."""

import math
import random
from typing import List, Tuple


def hybrid_score(
    prob: float,
    norm_privacy: float,
    sim_score: float,
    perplexity: float,
    w_prob: float = 1.0,
    w_privacy: float = 0.0,
    w_perplexity: float = 0.0,
) -> float:
    ppl_term = w_perplexity / (math.log(perplexity) if perplexity > 1.0 else 1.0)
    return w_prob * prob + w_privacy * norm_privacy * sim_score + ppl_term


def normalize(target: float, max_val: float, min_val: float) -> float:
    if max_val == min_val:
        return 0.0
    return (target - min_val) / (max_val - min_val)


def sensitivity(values: List[float]) -> float:
    if not values:
        return 0.0
    return abs(max(values) - min(values))


def scale_sensitivity(predictions: List[Tuple[str, float]], sens: float) -> List[Tuple[str, float]]:
    if sens == 0:
        return predictions
    return [(w, s / sens) for w, s in predictions]


def exponential_mechanism(
    epsilon: float,
    candidates: List[Tuple[str, float]],
    gamma: float = 1.0,
    scale: float = 0.5,
) -> Tuple[str, float]:
    if not candidates:
        raise ValueError("Empty candidates")
    scores = [(w, math.exp((epsilon / gamma) * s * scale)) for w, s in candidates]
    total = sum(v for _, v in scores)
    normalized = [(w, v / total) for w, v in scores]
    normalized.sort(key=lambda x: x[1], reverse=True)
    weights = [w for _, w in normalized]
    selected = random.choices(normalized, weights=weights, k=1)
    return selected[0][0], selected[0][1]
