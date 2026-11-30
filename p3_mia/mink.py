"""Min-K%++ equations from zjysteven/mink-plus-plus (see THIRD_PARTY.md)."""

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, reduce
from jaxtyping import Float, Int
from torch import Tensor


def token_statistics(
    logits: Float[Tensor, "token vocab"], targets: Int[Tensor, "token"]
) -> Tuple[Tensor, Tensor, Tensor]:
    assert logits.dtype == torch.float32
    probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    true_logp = log_probs.gather(-1, rearrange(targets, "t -> t 1"))[:, 0]
    mu = reduce(probs * log_probs, "t v -> t", "sum")
    variance = reduce(probs * torch.square(log_probs), "t v -> t", "sum") - mu.square()
    return true_logp, mu, variance


def score_statistics(
    logp: np.ndarray, mu: np.ndarray, variance: np.ndarray, ratios: List[float]
) -> Dict[str, Any]:
    assert logp.shape == mu.shape == variance.shape
    finite = bool(
        np.isfinite(logp).all()
        and np.isfinite(mu).all()
        and np.isfinite(variance).all()
    )
    bad_variance = int((variance <= 0).sum())
    valid = finite and bad_variance == 0 and len(logp) > 0
    # No epsilon, clipping, or dropping invalid tokens: undefined scores stay null.
    z = (logp - mu) / np.sqrt(variance) if valid else None
    scores: Dict[str, Optional[float]] = {}
    reasons: Dict[str, str] = {}
    for ratio in ratios:
        count = int(len(logp) * ratio)  # exact author convention: floor(n * ratio)
        for name, values in [("mink", logp if finite else None), ("minkpp", z)]:
            key = f"{name}_{round(ratio * 100)}"
            value = (
                float(np.mean(np.sort(values)[:count]))
                if count and values is not None
                else None
            )
            if value is not None and not math.isfinite(value):
                value = None
            scores[key] = value
            if value is None:
                reasons[key] = (
                    "floor_nk_zero"
                    if count == 0
                    else (
                        "nonfinite_or_nonpositive_variance"
                        if name == "minkpp"
                        else "nonfinite_logp"
                    )
                )
    scores["mean_logp"] = (
        float(np.mean(logp)) if len(logp) and np.isfinite(logp).all() else None
    )
    return dict(
        scores=scores,
        null_reasons=reasons,
        scored_tokens=len(logp),
        nonpositive_variance_tokens=bad_variance,
        finite_statistics=finite,
    )
