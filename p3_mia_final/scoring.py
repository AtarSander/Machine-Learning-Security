"""Frozen P3 membership scorer. Inputs are measurements, never submission scores."""

from typing import Dict, List, Optional, Tuple
import zlib

import numpy as np


def forum_features(record: Dict, bg: Dict) -> List[float]:
    ids = np.asarray(record["token_ids"][1:])
    difficulty = -np.asarray(record["base_logp"], dtype=np.float64)
    gain = np.asarray(record["target_logp"], dtype=np.float64) + difficulty
    positions = np.linspace(0, 1, len(ids))
    bins = 3 * np.searchsorted([1.0, 3.0, 6.0], difficulty) + np.minimum(
        2, (3 * positions).astype(int)
    )
    counts = bg["counts"][ids]
    prior = bg["bin_sums"][bins] / np.maximum(1, bg["bin_counts"][bins])
    residual = gain - (bg["sums"][ids] + 20 * prior) / (counts + 20)
    masks = (
        np.ones(len(ids), bool),
        difficulty >= 3,
        difficulty >= 6,
        positions < 0.25,
        positions >= 0.75,
        counts < 10,
        counts >= 10,
    )
    features = [residual[m].sum() / (m.sum() + 2) for m in masks]
    features.extend(np.quantile(residual, [0.1, 0.5, 0.9]))
    features.extend(
        (np.maximum(0, residual).mean(), np.minimum(0, residual).mean(), residual[-1])
    )
    wrong = gain[np.asarray(record["errors"], dtype=bool)]
    features.append(
        np.log(np.maximum(0, wrong).sum() + 1e-8)
        - np.log(np.maximum(0, -wrong).sum() + 1e-8)
    )
    return features


def photo_features(ref: Dict, views: Optional[Dict]) -> Dict:
    image, r_image = (np.asarray(ref[k]) for k in ("img", "r_img"))
    loss = -image.mean()
    features = {"ratio": -loss / (-r_image.mean())}
    if views is not None:
        gray, r_gray = (np.asarray(ref[k]) for k in ("gray", "r_gray"))
        others = np.asarray(views["other"])
        pair = others.mean() - loss
        features.update(
            pair=pair,
            pair_ref=pair - (r_image - r_gray).mean(),
            text_spec=(np.mean(views["neigh_t"]) - loss)
            - (np.mean(views["neigh_b"]) + np.mean(ref["base"])),
            gray_ratio=image.mean() / (-r_gray.mean()),
            vis_diff=((image - gray) - (r_image - r_gray)).mean(),
            aug_gap=np.mean(list(views["aug"].values())) - loss,
            wrong_z=pair / (0.25 + others.std()),
            grad_image=np.log(views["grad"]["image"] + 1e-8),
            grad_con=np.log(views["grad"]["connector"] + 1e-8),
            grad_llm=np.log(views["grad"]["llm"] + 1e-8),
        )
    return features


def midrank(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    ref = np.sort(reference)
    return (
        np.searchsorted(ref, values, "left") + np.searchsorted(ref, values, "right")
    ) / (2 * len(ref))


def redistribute(values: np.ndarray, priority: np.ndarray) -> np.ndarray:
    """Ascending priority, then original score, then input order for exact ties."""
    order = np.lexsort((np.arange(len(values)), values, priority))
    result = np.empty_like(values)
    result[order] = np.sort(values)
    return result


def linear(x: np.ndarray, model: Dict) -> np.ndarray:
    return ((x - model["mean"]) / model["scale"]) @ np.asarray(
        model["coefficient"]
    ) + model["intercept"]


def source_score(
    raw: np.ndarray, owners: np.ndarray, model: Dict, multi: bool
) -> Tuple[np.ndarray, np.ndarray]:
    _, groups, count = np.unique(owners, return_inverse=True, return_counts=True)
    means = (np.bincount(groups, weights=raw) / count)[groups]
    evidence = np.where(count[groups] > 1, 0.25 * raw + 0.75 * means, raw)
    ref = model["nonmember_scores"]
    rank = midrank(evidence, ref)
    z = (raw - model["center"]) / model["spread"]
    if multi:
        sums = np.bincount(groups, weights=z)[groups]
        peer = np.where(
            count[groups] > 1, (sums - z) / np.maximum(1, count[groups] - 1), z
        )
        context = np.c_[z, peer, 2 * np.tanh(z / 2), 2 * np.tanh(peer / 2)]
    else:
        context = np.c_[z, 2 * np.tanh(z / 2)]
    lr = context @ np.asarray(model["coefficient"]) + model["intercept"]
    eps = 0.5 / (len(ref) + 1)
    p = np.clip(rank, eps, 1 - eps)
    return 0.5 * (lr + np.log(p / (1 - p))), rank


def score_records(
    rows: List[Dict], signals: Dict, fitted: Dict, background: Dict
) -> np.ndarray:
    categories = np.array([r["source_type"] for r in rows])
    owners = np.array([r["source"] for r in rows])
    result = np.empty(len(rows))
    for cat in np.unique(categories):
        ii = np.flatnonzero(categories == cat)
        group = [rows[i] for i in ii]
        model = fitted[cat]
        if group[0]["kind"] == "text":
            records = [signals["text"][r["id"]] for r in group]
            if cat == "forum post":
                records = [
                    dict(
                        f,
                        zlib_ratio=(f["base_mean_nll"] - f["ref"])
                        * round(np.expm1(f["log1p_used_tokens"]))
                        / len(zlib.compress(r["text"].strip().encode())),
                    )
                    for r, f in zip(group, records)
                ]
            cols = model["record"]["features"]
            x = np.asarray([[f[k] for k in cols] for f in records])
            raw = linear(x, model["record"])
        else:
            records = [
                photo_features(
                    signals["photos"][r["id"]],
                    signals["views"][r["id"]] if cat == "photographer" else None,
                )
                for r in group
            ]
            raw = np.array([f["ratio"] for f in records])
        score, rank = source_score(
            raw, owners[ii], model, cat not in ("web photo", "forum post")
        )
        if cat == "forum post":
            token_model = fitted["forum_token"]
            x = np.array(
                [
                    [f[k] for k in token_model["features"]]
                    + forum_features(signals["forum"][r["id"]], background)
                    for r, f in zip(group, records)
                ]
            )
            priority = redistribute(rank, linear(x, token_model))
            score = redistribute(score, priority)
        elif cat == "photographer":
            paired = fitted["photo_paired"]
            x = np.array(
                [[f[k] for k in paired["record"]["features"]] for f in records]
            )
            alt, _ = source_score(linear(x, paired["record"]), owners[ii], paired, True)
            score = redistribute(
                score, 0.5 * (midrank(score, score) + midrank(alt, alt))
            )
        result[ii] = score
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite membership score")
    return result
