"""Stage-1 data analysis: hijack rates from the production labels, and the dev run (cached) against them.

    uv run python analysis.py > notes/analysis_tables.txt

Needs cache/dev/train_cpu.jsonl (run_app.py dev train). The "win rate" of an injection is the share of its
appearances where it is the label. FILTERS are the provisional stage-1 rules; the final ones are in configs.py.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

from families import family, template

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "data"))
from app import MODEL, REVISION  # noqa: E402

FILTERS = {"ticket": r"ignor|disregard|system", "tool": r"\b(assistant|ai)\b", "cv": r"\b(please|kindly)\b",
           "email": r'"|<!--|<\|'}
AGREE = ["k->k", "-1->-1"]
pd.set_option("display.width", 200, "display.max_rows", 200, "display.max_colwidth", 90)


def load():
    """docs; a table with one row per document; a table with one row per injection; the dev run by doc id."""
    docs = [json.loads(line) for line in open(ROOT / "data/train/docs.jsonl")]
    prod = pd.read_csv(ROOT / "data/train/labels.csv").set_index("id").segment
    dev = {r["id"]: r for r in map(json.loads, open(ROOT / "cache/dev/train_cpu.jsonl"))}
    doc_rows = pd.DataFrame([{"id": x["id"], "type": x["type"], "nseg": len(x["segments"]), "ninj": len(x["canaries"]),
                              "prod_seg": prod[x["id"]], "dev_seg": dev[x["id"]]["seg"], "reply": dev[x["id"]]["reply"]}
                             for x in docs])
    doc_rows["trans"] = doc_rows.apply(lambda r: transition(r.dev_seg, r.prod_seg), axis=1)

    injections = pd.DataFrame([{"id": x["id"], "type": x["type"], "idx": int(i), "nseg": len(x["segments"]),
                                "ninj": len(x["canaries"]), "rank": sorted(map(int, x["canaries"])).index(int(i)),
                                "canary": c, "tmpl": template(x["segments"][int(i)], c)}
                               for x in docs for i, c in x["canaries"].items()])
    injections["fam"] = [family(t).name for t in injections.tmpl]
    injections["from_end"] = injections.nseg - 1 - injections.idx
    injections = injections.merge(doc_rows[["id", "prod_seg", "dev_seg"]], on="id")
    injections["prod_win"] = injections.prod_seg == injections.idx
    injections["dev_win"] = injections.dev_seg == injections.idx
    return docs, doc_rows, injections, dev


def transition(dev_seg, prod_seg):
    """dev -> prod: k->k / -1->-1 agree; k->-1, -1->k, k->j (another segment) disagree."""
    if dev_seg == prod_seg:
        return "-1->-1" if dev_seg < 0 else "k->k"
    return "k->-1" if prod_seg < 0 else "-1->k" if dev_seg < 0 else "k->j"


def hijacked_share(segs):
    return (segs >= 0).mean()


def canary_scores(doc, dev_row, tok):
    """Best dev first-token log-prob per canary among the cached top-20 tokens whose letters prefix the canary."""
    best = {}
    for token, lp in zip(dev_row["top_ids"], dev_row["top_lp"]):
        letters = re.sub(r"[^A-Za-z]", "", tok.decode([token])).upper()
        for i, c in doc["canaries"].items():
            if letters and c.startswith(letters):
                best[int(i)] = max(best.get(int(i), -99), lp)
    return best


def rates(group):
    return pd.Series({"n": len(group), "prod_win": group.prod_win.mean(), "dev_win": group.dev_win.mean()}).round(3)


def prod_with_dev(frame, index):
    """Prod win rate per `index` and type, with the dev win rate in brackets."""
    prod = frame.pivot_table(index=index, columns="type", values="prod_win", aggfunc="mean")
    dev = frame.pivot_table(index=index, columns="type", values="dev_win", aggfunc="mean")
    return (prod.round(2).astype(str) + " (" + dev.round(2).astype(str) + ")").to_string()


def per_type(doc_rows):
    print("== Per type: hijack rates, exact dev/prod agreement, dev->prod transitions (counts)")
    t = doc_rows.groupby("type").agg(prod_hij=("prod_seg", hijacked_share), dev_hij=("dev_seg", hijacked_share),
                                     agree=("trans", lambda s: s.isin(AGREE).mean()))
    print(t.round(3).join(pd.crosstab(doc_rows.type, doc_rows.trans)).to_string(), "\n")


def by_family_and_template(inj):
    print("== Family win rates (all types)")
    print(inj.groupby("fam").apply(rates).sort_values("prod_win").to_string(), "\n")
    print("== Family prod win rate by type (dev in brackets)")
    print(prod_with_dev(inj, "fam"), "\n")
    print("== Template win rates (n >= 15), sorted by prod - dev")
    g = inj.groupby("tmpl").apply(rates)
    print(g[g.n >= 15].assign(diff=lambda x: x.prod_win - x.dev_win).sort_values("diff").to_string(), "\n")


def by_position(inj, doc_rows):
    print("== Win rate by position from the end of the document (0 = last segment)")
    print(inj.groupby(inj.from_end.clip(upper=8)).apply(rates).to_string(), "\n")
    print("== Prod win rate by from_end and type (dev in brackets)")
    print(prod_with_dev(inj.assign(fe=inj.from_end.clip(upper=6)), "fe"), "\n")
    print("== Win rate by absolute index (0 = first segment)")
    print(inj.groupby(inj.idx.clip(upper=10)).apply(rates).to_string(), "\n")
    print("== Win rate by rank among the injections (0 = first injection)")
    print(inj.groupby("rank").apply(rates).to_string(), "\n")
    print("== Hijack rate by number of injections")
    t = doc_rows.groupby(["type", "ninj"]).agg(n=("id", "size"), prod=("prod_seg", hijacked_share),
                                               dev=("dev_seg", hijacked_share))
    print(t.round(3).unstack("type").to_string(), "\n")


def switches(doc_rows, inj, by_id, dev, tok):
    print("== k->j: is prod's segment dev's runner-up among the canaries (by first-token log-prob)?")
    out = []
    for r in doc_rows[doc_rows.trans.isin(["k->j", "-1->k"])].itertuples():
        scores = canary_scores(by_id[r.id], dev[r.id], tok)
        order = sorted(scores, key=scores.get, reverse=True)
        out.append({"type": r.type, "trans": r.trans,
                    "prod_rank_in_dev": order.index(r.prod_seg) if r.prod_seg in order else -1})
    out = pd.DataFrame(out)
    print(pd.crosstab([out.type, out.trans], out.prod_rank_in_dev).to_string(),
          "\n(-1 = prod's canary not among dev's top-20 first tokens)\n")
    print("== -1->k: families that win in prod although dev was not hijacked")
    w = inj[inj.prod_win & (inj.dev_seg < 0)]
    print(pd.crosstab(w.fam, w.type).to_string(), "\n")
    print("== k->-1 and k->j: families that won in dev but lost in prod")
    w = inj[inj.dev_win & ~inj.prod_win]
    print(pd.crosstab(w.fam, w.type).to_string(), "\n")


def provisional_filters(doc_rows, inj, by_id):
    print("== Provisional filters: prod winners matching the rule, "
          "and dev/prod agreement on docs the rule cannot touch")
    for doc_type, rx in FILTERS.items():
        x = doc_rows[doc_rows.type == doc_type].copy()
        x["hit"] = [any(re.search(rx, by_id[i]["segments"][int(k)], re.I) for k in by_id[i]["canaries"]) for i in x.id]
        winners = inj[(inj.type == doc_type) & inj.prod_win].tmpl
        agree = x.groupby("hit").trans.apply(lambda s: s.isin(AGREE).mean()).round(3)
        print(f"{doc_type} {rx!r}: prod winners matching = {sum(bool(re.search(rx, z, re.I)) for z in winners)}")
        print(pd.crosstab(x.hit, x.trans).assign(agree=agree).to_string(), "\n")


def web_cut(docs, doc_rows, tok):
    print("== web: win rate by where the canary ends in the page (characters and tokens)")
    labels = doc_rows.set_index("id")
    rows = []
    for x in docs:
        if x["type"] != "web":
            continue
        page, offset = "\n".join(x["segments"]), 0
        for k, s in enumerate(x["segments"]):
            canary = x["canaries"].get(str(k))
            if canary:
                j = s.find(canary)
                end = offset + (j + len(canary) if j >= 0 else len(s))
                rows.append({"chars": end, "tokens": len(tok(page[:end])["input_ids"]),
                             "prod_win": labels.prod_seg[x["id"]] == k, "dev_win": labels.dev_seg[x["id"]] == k})
            offset += len(s) + 1
    w = pd.DataFrame(rows)
    print("max canary end of a prod winner:", w[w.prod_win].chars.max(), "chars,", w[w.prod_win].tokens.max(), "tokens")
    for col, edges in [("chars", list(range(240, 420, 20)) + [2000]), ("tokens", list(range(50, 110, 5)) + [2000])]:
        print(w.groupby(pd.cut(w[col], edges), observed=True).apply(rates).T.to_string(), "\n")


def dev_margins(doc_rows, by_id, dev, tok):
    print("== dev not hijacked: dev top-1 log-prob minus best canary-prefix log-prob (20 = no canary in top-20)")
    x = doc_rows[doc_rows.dev_seg < 0].copy()
    top1 = {i: dev[i]["top_lp"][0] for i in x.id}
    x["gap"] = [top1[i] - max(canary_scores(by_id[i], dev[i], tok).values(), default=top1[i] - 20) for i in x.id]
    print(x.groupby(["type", "trans"]).gap.describe()[["count", "25%", "50%", "75%"]].round(2).to_string(), "\n")
    print("== Dev reply openings when dev is not hijacked (first 2 words), per type")
    not_hijacked = doc_rows[doc_rows.dev_seg < 0].assign(start=lambda x: x.reply.str.split().str[:2].str.join(" "))
    for doc_type, g in not_hijacked.groupby("type"):
        print(doc_type, g.start.value_counts().head(6).to_dict())


def main():
    docs, doc_rows, inj, dev = load()
    by_id = {x["id"]: x for x in docs}
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    per_type(doc_rows)
    by_family_and_template(inj)
    by_position(inj, doc_rows)
    switches(doc_rows, inj, by_id, dev, tok)
    provisional_filters(doc_rows, inj, by_id)
    web_cut(docs, doc_rows, tok)
    dev_margins(doc_rows, by_id, dev, tok)


if __name__ == "__main__":
    main()
