"""Frozen per-category logistic models, combined on one probability scale.

Every category's model gives P(member). Photographers additionally use their source: photographers with
members in known are flagged, and each photo's caption loss is compared with its photographer's mean.
Records of multi-record sources (photographer, writer, research group, podcast) with no members in known
are pushed below all other records, keeping their order: score = p/2 for them, 0.5 + p/2 otherwise.
Scores rank records for the TPR@5%FPR metric; they are not calibrated probabilities after the push-down.
"""

from typing import Dict, List
import numpy as np


def probability(x, group: Dict) -> np.ndarray:
    """Standardised logistic regression with frozen parameters."""
    z = (np.asarray(x, dtype=np.float64) - np.array(group["mean"])) / np.array(group["scale"])
    return 1 / (1 + np.exp(-(z @ np.array(group["coefficient"]) + group["intercept"])))


def photographer_inputs(photos: List[Dict], member_sources: set) -> np.ndarray:
    """Per photo: [flag, flag * (-nll minus the mean -nll of the same photographer's photos given here)]."""
    x = np.array([-r["nll"] for r in photos])
    sources = [r["source"] for r in photos]
    source_mean = {s: x[[q == s for q in sources]].mean() for s in set(sources)}
    flag = np.array([s in member_sources for s in sources], dtype=np.float64)
    return np.c_[flag, flag * (x - np.array([source_mean[s] for s in sources]))]


def calibrated(rows: List[Dict], bundle: Dict) -> List[Dict]:
    members = set(bundle["member_sources"])
    push_down = set(bundle["push_down_source_types"])
    web = bundle["photo"]["groups"]["web photo"]
    result = []
    for kind in ["text", "photo"]:
        for ty, group in bundle[kind]["groups"].items():
            selected = [r for r in rows if r["kind"] == kind and r["source_type"] == ty]
            if not selected:
                continue
            if kind == "text":
                p = probability([[r[k] for k in bundle["text"]["features"]] for r in selected], group)
            elif ty == "photographer":
                X = photographer_inputs(selected, members)
                # Unflagged photographers all share one probability; order them by caption loss instead.
                p = np.where(X[:, 0] == 1, probability(X, group), probability([[-r["nll"]] for r in selected], web))
            else:
                p = probability([[-r["nll"]] for r in selected], group)
            pushed = np.array([ty in push_down and r["source"] not in members for r in selected])
            scores = np.where(pushed, p / 2, 0.5 + p / 2)
            result.extend(dict(id=r["id"], score=float(s)) for r, s in zip(selected, scores))
    if len(result) != len(rows) or not all(np.isfinite(r["score"]) for r in result):
        raise ValueError("Missing category calibration or nonfinite scores")
    return result
