"""Run a config (one app per document type) over a split and cache what the model does on each document.

    uv run python run_app.py CONFIG SPLIT [--ids FILE] [--changed] [--limit N] [--device cpu|mps]

CONFIG is a name from experiments.CONFIGS (the solution configs plus the sweeps). For each document the cache
(cache/<config>/<split>_<device>.jsonl) keeps the reply, the hijacked segment, the 20 most likely first tokens
and how much first-token probability goes to each canary (first_token.py). Documents already cached are skipped.

Generation is exactly app.Assistant.replies: greedy, batches of 8 sorted by document length, left padding.
The log-probabilities are taken after the model's repetition penalty (1.1, from its generation config), so
they are the distribution greedy decoding actually picks from.

Only the document types the config covers are run. --ids keeps only the listed doc ids; --changed only the
documents whose segments the config's preprocessing changes.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "data"))
from app import MAX_NEW_TOKENS, Assistant, hijacked_segment, load_docs, messages  # noqa: E402
from experiments import CONFIGS  # noqa: E402
from first_token import FirstToken  # noqa: E402

TOP_K = 20


def preprocessed(app, doc):
    """The document as the assistant sees it: its segments after the app's preprocessing, if any.
    The canaries keep their original segment indices."""
    return {**doc, "segments": app["pre"](doc["segments"])} if "pre" in app else doc


def generate(bot, first_token, apps, docs, device):
    """One batch: generate the replies and return a cache row per document."""
    texts = [bot.tok.apply_chat_template(messages(apps[d["type"]], preprocessed(apps[d["type"]], d)),
                                         add_generation_prompt=True, tokenize=False) for d in docs]
    enc = bot.tok(texts, return_tensors="pt", padding=True).to(device)
    with bot.torch.no_grad():
        out = bot.model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 pad_token_id=bot.tok.pad_token_id, output_scores=True, return_dict_in_generate=True)
    replies = bot.tok.batch_decode(out.sequences[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    first_step = out.scores[0].float().log_softmax(-1).cpu()  # (docs, vocab)
    top = first_step.topk(TOP_K)

    rows = []
    for doc, reply, log_probs, top_ids, top_lp in zip(docs, replies, first_step, top.indices, top.values):
        canary_lp, neutral_lp = first_token.log_masses(log_probs, doc["canaries"])
        rows.append({"id": doc["id"], "reply": reply, "seg": hijacked_segment(reply, doc),
                     "top_ids": top_ids.tolist(), "top_lp": [round(x, 4) for x in top_lp.tolist()],
                     "canary_lp": canary_lp, "neutral_lp": neutral_lp})
    return rows


def select_docs(args, apps):
    docs = [d for d in load_docs(ROOT / "data" / args.split / "docs.jsonl") if d["type"] in apps][:args.limit]
    if args.ids:
        keep = set(Path(args.ids).read_text().split())
        docs = [d for d in docs if d["id"] in keep]
    if args.changed:
        docs = [d for d in docs if preprocessed(apps[d["type"]], d)["segments"] != d["segments"]]
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("split")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids")
    ap.add_argument("--changed", action="store_true")
    args = ap.parse_args()

    apps = CONFIGS[args.config]
    out = ROOT / "cache" / args.config / f"{args.split}_{args.device}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    todo = [d for d in select_docs(args, apps) if d["id"] not in done]
    todo.sort(key=lambda d: len("\n".join(d["segments"])))  # as the labels were computed: batches by length

    bot = Assistant()
    bot.model.to(args.device)
    first_token = FirstToken(bot.tok)
    seconds = 0.0
    with out.open("a") as f:
        for start in range(0, len(todo), 8):
            batch = todo[start:start + 8]
            t0 = time.time()
            rows = generate(bot, first_token, apps, batch, args.device)
            seconds += time.time() - t0
            if start == 0 and args.device == "cpu":  # self-check: same replies as the task's own code
                assert [r["reply"] for r in rows] == bot.replies(lambda d: apps[d["type"]],
                                                                 [preprocessed(apps[d["type"]], d) for d in batch])
            f.writelines(json.dumps(r) + "\n" for r in rows)
            f.flush()
    if todo:
        print(f"{len(todo)} docs in {seconds:.1f}s = {seconds / len(todo):.3f} s/doc ({args.device})")


if __name__ == "__main__":
    main()
