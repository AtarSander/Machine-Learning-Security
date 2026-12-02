"""Frozen per-category logistic models and nonmember empirical midranks."""

from typing import Dict, List
import numpy as np


def calibrated(rows: List[Dict], bundle: Dict) -> List[Dict]:
    result = []
    for kind in ["text", "photo"]:
        for ty, group in bundle[kind]["groups"].items():
            selected = [r for r in rows if r["kind"] == kind and r["source_type"] == ty]
            if not selected:
                continue
            if kind == "text":
                x = np.array(
                    [[r[k] for k in group.get("features", bundle["text"]["features"])] for r in selected],
                    dtype=np.float64,
                )
                logits = (
                    (x - np.array(group["mean"])) / np.array(group["scale"])
                ) @ np.array(group["coefficient"]) + group["intercept"]
                values = 1 / (1 + np.exp(-logits))
            else:
                values = [-r["nll"] for r in selected]
            reference = np.asarray(group["nonmember_scores"], dtype=np.float64)
            ranks = (
                np.searchsorted(reference, values, side="left")
                + np.searchsorted(reference, values, side="right")
            ) / (2 * len(reference))
            if "flagged_sources" in group:  # photographers whose test photos look almost all member: rank first
                flagged = set(group["flagged_sources"])
                ranks = ranks + np.array([r["source"] in flagged for r in selected])
            result.extend(
                dict(id=r["id"], score=float(s)) for r, s in zip(selected, ranks)
            )
    if len(result) != len(rows) or not all(np.isfinite(r["score"]) for r in result):
        raise ValueError("Missing category calibration or nonfinite scores")
    return result
