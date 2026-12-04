"""Frozen per-category models, evidence shared within a source, and nonmember empirical midranks."""

from typing import Dict, List
import numpy as np


def evidence(rows: List[Dict], group: Dict, features: List[str]) -> np.ndarray:
    """Membership evidence of records of one category: the average of each record's own value and its source's mean.

    On test, sources look all member or all nonmember (see AGENTS.md), so the other records of a source count too.
    A source with a single record (forum posts, web photos) keeps its own value.
    """
    if "coefficient" in group:
        x = np.array([[r[k] for k in group.get("features", features)] for r in rows], dtype=np.float64)
        values = ((x - np.array(group["mean"])) / np.array(group["scale"])) @ np.array(
            group["coefficient"]
        ) + group["intercept"]
    else:
        values = np.array([-r["nll"] / r["reference_nll"] for r in rows])
    _, source = np.unique([r["source"] for r in rows], return_inverse=True)
    source_mean = np.bincount(source, values) / np.bincount(source)
    return (values + source_mean[source]) / 2


def calibrated(rows: List[Dict], bundle: Dict) -> List[Dict]:
    result = []
    for kind in ["text", "photo"]:
        for ty, group in bundle[kind]["groups"].items():
            selected = [r for r in rows if r["kind"] == kind and r["source_type"] == ty]
            if not selected:
                continue
            values = evidence(selected, group, bundle["text"]["features"])
            reference = np.asarray(group["nonmember_scores"], dtype=np.float64)
            ranks = (
                np.searchsorted(reference, values, side="left")
                + np.searchsorted(reference, values, side="right")
            ) / (2 * len(reference))
            result.extend(
                dict(id=r["id"], score=float(s)) for r, s in zip(selected, ranks)
            )
    if len(result) != len(rows) or not all(np.isfinite(r["score"]) for r in result):
        raise ValueError("Missing category calibration or nonfinite scores")
    return result
