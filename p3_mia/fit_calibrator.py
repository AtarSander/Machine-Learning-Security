"""Refit calibrator.json: the team's text models plus source handling (see calibration.py and AGENTS.md).

Keeps the team's text models unchanged and adds, per text category, `member_threshold` = the 95th
percentile of known nonmembers' probabilities, used to flag writer / research group / podcast sources
from the scored records themselves. Fits the two photo models on all known photos and stores the
photographers with members in known. Needs data/known.jsonl, data/test.jsonl, cache/photo_signals.json
and cache/text_features.json. A photo's caption loss is the mean of its cached per-token losses under T
given the image, i.e. the `nll` that features.photo_features computes.
"""

import collections
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from calibration import calibrated, detected_sources, photographer_inputs, probability

DETECTED = ["writer", "research group", "podcast"]  # sources flagged from test scores, not known labels
MIN_RECORDS = 4  # test sources have 0-1 or 6+ records above the threshold


def fit(X, y):
    """Standardised logistic regression (C=1, lbfgs, max_iter=2000, as for the team's text models)."""
    scaler = StandardScaler().fit(X)
    model = LogisticRegression(C=1.0, max_iter=2000).fit(scaler.transform(X), y)
    return dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(), coefficient=model.coef_[0].tolist(),
                intercept=float(model.intercept_[0]), fitted_records=len(y), fitted_members=int(sum(y)))


def cached_features(rows):
    """Feature records as features.py writes them, rebuilt from the caches."""
    photos = [dict(id=c["id"], nll=-float(np.mean(c["img"]))) for c in json.load(open("cache/photo_signals.json"))]
    texts = json.load(open("cache/text_features.json"))
    return [rows[f["id"]] | f | {"kind": rows[f["id"]]["kind"]} for f in texts + photos if f["id"] in rows]


if __name__ == "__main__":
    known = {r["id"]: r for r in map(json.loads, open("data/known.jsonl"))}
    features = cached_features(known)
    photographers = sorted({r["source"] for r in known.values() if r["member"] and r["source_type"] == "photographer"})
    assert len(photographers) == 12

    bundle = json.load(open("calibrator.json"))
    for ty, group in bundle["text"]["groups"].items():
        group.pop("nonmember_scores", None)
        nonmembers = [r for r in features if r["source_type"] == ty and not r["member"]]
        group["member_threshold"] = float(np.quantile(probability(
            [[r[k] for k in bundle["text"]["features"]] for r in nonmembers], group), 0.95))
    bundle["text"]["output"] = "P(member) from the frozen logistic model; combined in calibration.py."
    web = [r for r in features if r["source_type"] == "web photo"]
    pg = [r for r in features if r["source_type"] == "photographer"]
    bundle["photo"] = {
        "method": "web photo: LR on -caption NLL; photographer: LR on [flag, flag * (-NLL minus photographer mean)]",
        "max_len": 256,
        "groups": {
            "photographer": fit(photographer_inputs(pg, set(photographers)), [r["member"] for r in pg]),
            "web photo": fit([[-r["nll"]] for r in web], [r["member"] for r in web]),
        },
    }
    for key in ["member_sources", "flagged_sources"]:
        bundle.pop(key, None)
    bundle["flagged_photographers"] = photographers
    bundle["source_detection"] = {"types": DETECTED, "min_records": MIN_RECORDS}
    bundle["push_down_source_types"] = DETECTED
    bundle["schema_version"] = 3
    bundle["calibration"] = ("Per-category logistic P(member) on one scale. Writer/research/podcast sources are "
                             "flagged when >= min_records of their scored records exceed member_threshold; unflagged "
                             "ones are ranked below the rest (p/2 vs 0.5 + p/2). Photographers: flag from known members, "
                             "no push-down. Not probabilities.")
    bundle["validation_reference"] = ("Schema 2 (push-down by known-member sources) scored 0.414 on test vs 0.654 before. "
                                      "Known cannot validate source handling (test sources differ); no known estimate given.")

    # Self-check on test: the detection must find the clean split seen in AGENTS.md.
    test = {r["id"]: r for r in map(json.loads, open("data/test.jsonl"))}
    tf = cached_features(test)
    for ty in DETECTED:
        g = [r for r in tf if r["source_type"] == ty]
        group = bundle["text"]["groups"][ty]
        p = probability([[r[k] for k in bundle["text"]["features"]] for r in g], group)
        above = collections.Counter(r["source"] for r, x in zip(g, p) if x > group["member_threshold"])
        flagged = detected_sources(g, p, group["member_threshold"], MIN_RECORDS)
        middle = sorted(n for n in above.values() if 2 <= n < 6)
        print(f"test {ty}: {len(flagged)} of {len({r['source'] for r in g})} sources flagged; counts in 2-5: {middle}")
    json.dump(bundle, open("calibrator.json", "w"), indent=2)
    print(f"wrote calibrator.json ({len(photographers)} flagged photographers)")
