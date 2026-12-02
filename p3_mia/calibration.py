"""Frozen per-category logistic models, combined on one probability scale.

Every category's model gives P(member).
- Writer / research group / podcast sources are flagged from the records being scored, without labels:
  a source is flagged when at least `min_records` of its records score above its category's
  `member_threshold` (the 95th percentile of known nonmembers). Test sources split cleanly into 0-1 vs 6+.
- Photos of the photographers in `flagged_photographers` (members in known) are scored by caption loss
  relative to their photographer's mean; other photographers are scored by caption loss like web photos.
- Records of unflagged sources of the `push_down_source_types` are ranked below all other records,
  keeping their order: score = p/2 for them, 0.5 + p/2 otherwise.
Scores rank records for the TPR@5%FPR metric; they are not calibrated probabilities.
"""

import collections
from typing import Dict, List
import numpy as np


def probability(x, group: Dict) -> np.ndarray:
    """Standardised logistic regression with frozen parameters."""
    z = (np.asarray(x, dtype=np.float64) - np.array(group["mean"])) / np.array(group["scale"])
    return 1 / (1 + np.exp(-(z @ np.array(group["coefficient"]) + group["intercept"])))


def photographer_inputs(photos: List[Dict], flagged_sources: set) -> np.ndarray:
    """Per photo: [flag, flag * (-nll minus the mean -nll of the same photographer's photos given here)]."""
    x = np.array([-r["nll"] for r in photos])
    sources = [r["source"] for r in photos]
    source_mean = {s: x[[q == s for q in sources]].mean() for s in set(sources)}
    flag = np.array([s in flagged_sources for s in sources], dtype=np.float64)
    return np.c_[flag, flag * (x - np.array([source_mean[s] for s in sources]))]


def detected_sources(records: List[Dict], p: np.ndarray, threshold: float, min_records: int) -> set:
    """Sources with at least min_records records scoring above threshold (label-free)."""
    counts = collections.Counter(r["source"] for r, x in zip(records, p) if x > threshold)
    return {s for s, n in counts.items() if n >= min_records}


def calibrated(rows: List[Dict], bundle: Dict) -> List[Dict]:
    photographers = set(bundle["flagged_photographers"])
    detection = bundle["source_detection"]
    push_down = set(bundle["push_down_source_types"])
    web = bundle["photo"]["groups"]["web photo"]
    result = []
    for kind in ["text", "photo"]:
        for ty, group in bundle[kind]["groups"].items():
            selected = [r for r in rows if r["kind"] == kind and r["source_type"] == ty]
            if not selected:
                continue
            flagged = set()
            if kind == "text":
                p = probability([[r[k] for k in bundle["text"]["features"]] for r in selected], group)
                if ty in detection["types"]:
                    flagged = detected_sources(selected, p, group["member_threshold"], detection["min_records"])
            elif ty == "photographer":
                X = photographer_inputs(selected, photographers)
                p = np.where(X[:, 0] == 1, probability(X, group), probability([[-r["nll"]] for r in selected], web))
                flagged = photographers
            else:
                p = probability([[-r["nll"]] for r in selected], group)
            pushed = np.array([ty in push_down and r["source"] not in flagged for r in selected])
            scores = np.where(pushed, p / 2, 0.5 + p / 2)
            result.extend(dict(id=r["id"], score=float(s)) for r, s in zip(selected, scores))
    if len(result) != len(rows) or not all(np.isfinite(r["score"]) for r in result):
        raise ValueError("Missing category calibration or nonfinite scores")
    return result
