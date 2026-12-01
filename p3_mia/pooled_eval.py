"""Pooled TPR@5%FPR over all known records (the leaderboard ranks all records together).

Compares putting categories on one scale by known-nonmember midrank (as in calibration.py) or by
calibrated probability, current vs new photo scoring, and pushing sources without known members
to the bottom. Needs cache/photo_signals.json and cache/text_features.json.
"""

import json

import numpy as np

from photo_eval import load, matrix, oof_prob, tpr_at

TEXT_CATEGORIES = ["forum post", "writer", "research group", "podcast"]
TEXT_FEATURES = ["ref", "minkpp_70", "log1p_used_tokens", "base_mean_nll"]  # the team's, unchanged
MULTI_RECORD = ["photographer", "writer", "research group", "podcast"]  # sources shared by known and test
WEB_FEATURES = ["L_img", "L_gray", "L_base", "log_len"] + [f"top{k}_noimg_vs_base" for k in [10, 20, 30]]


def midrank(scores, nonmember_scores):
    """(count below + half the ties) / N among known nonmembers, as in calibration.py."""
    ref = np.sort(nonmember_scores)
    return (np.searchsorted(ref, scores, "left") + np.searchsorted(ref, scores, "right")) / (2 * len(ref))


def photographer_new(g, member_sources):
    """Flag photographers with known members; inside them, caption loss minus the photographer's mean."""
    x = -matrix(g, ["L_img"])[:, 0]
    flag = np.array([r["source"] in member_sources for r in g], float)
    source_mean = {s: x[[r["source"] == s for r in g]].mean() for s in {r["source"] for r in g}}
    centred = x - np.array([source_mean[r["source"]] for r in g])
    return flag * 100 + centred, oof_prob(g, np.c_[flag, flag * centred])


def category_scores(known, new_photos, member_sources):
    """Per category: (records, OOF score for the midrank, OOF probability)."""
    out = {}
    for c in TEXT_CATEGORIES:
        g = [r for r in known if r["source_type"] == c]
        p = oof_prob(g, matrix(g, TEXT_FEATURES))
        out[c] = (g, p, p)
    for c in ["photographer", "web photo"]:
        g = [r for r in known if r["source_type"] == c]
        if not new_photos:  # current submission: raw caption loss
            x = -matrix(g, ["L_img"])[:, 0]
            out[c] = (g, x, oof_prob(g, x[:, None]))
        elif c == "photographer":
            out[c] = (g, *photographer_new(g, member_sources))
        else:
            p = oof_prob(g, matrix(g, WEB_FEATURES))
            out[c] = (g, p, p)
    return out


def pooled_tpr(cats, member_sources, mode, push_down):
    """Pool every category on one scale; records from sources without known members drop below everything."""
    scores, labels = [], []
    for c, (g, raw, prob) in cats.items():
        nonmember = np.array([r["member"] == 0 for r in g])
        s = midrank(raw, raw[nonmember]) if mode == "midrank" else prob.copy()
        s -= 10 * np.array([c in push_down and r["source"] not in member_sources for r in g])  # keeps internal order
        scores.append(s)
        labels += [r["member"] for r in g]
    return tpr_at(np.concatenate(scores), labels)


if __name__ == "__main__":
    rows = {r["id"]: r for r in map(json.loads, open("data/known.jsonl"))}
    texts = [rows[f["id"]] | f for f in json.load(open("cache/text_features.json")) if f["id"] in rows]
    known = [r for r in load() if r["split"] == "known"] + texts
    member_sources = {r["source"] for r in known if r["member"]}

    current = category_scores(known, False, member_sources)
    text_only = {c: current[c] for c in TEXT_CATEGORIES}
    print("Text only (team reported 0.666 with nested model selection):",
          f"midrank {pooled_tpr(text_only, member_sources, 'midrank', []):.3f},",
          f"probability {pooled_tpr(text_only, member_sources, 'prob', []):.3f}")

    print(f"\nPooled TPR@5%FPR over all {len(known)} known records")
    print(f"{'photo scoring':14s} {'pushed down':20s} midrank  probability")
    for name, new_photos in [("current", False), ("new", True)]:
        cats = category_scores(known, new_photos, member_sources)
        for push_name, push_down in [("nothing", []), ("photographers", ["photographer"]), ("all multi-record", MULTI_RECORD)]:
            print(f"{name:14s} {push_name:20s} {pooled_tpr(cats, member_sources, 'midrank', push_down):.3f}"
                  f"    {pooled_tpr(cats, member_sources, 'prob', push_down):.3f}")
