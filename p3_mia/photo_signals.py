"""Compute membership signals for every photo (known + test) and cache them in cache/photo_signals.json.

T = BUMAS-mini, B = original Qwen3-0.6B-Base. Every loss uses the S3 format: 49 image tokens, then caption + EOT,
with the loss on the caption only. Models run as in the team's features.py: FP32, eager attention.
Per-token log-probs are kept, so new aggregates need no rerun.
Runs on CUDA when available, else Apple MPS. Usage: python photo_signals.py [n_photos_for_a_smoke_test]
"""

import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from model.openbumas import IMAGE_PAD, BUMASMini, caption_example, load_image

DEV = "cuda" if torch.cuda.is_available() else "mps"
CACHE = Path("cache/photo_signals.json")
PAD = AutoTokenizer.from_pretrained("model/llm").convert_tokens_to_ids(IMAGE_PAD)
N_OTHER = 5  # other images per caption (pairing contrast)
N_NEIGHBOURS = 4  # edited captions per caption


def caption_logits(llm, ids, labels, image=None):
    """Logits and targets at the caption positions; `image` (49 x d) replaces the image-pad embeddings."""
    ids, labels = torch.tensor([ids], device=DEV), torch.tensor(labels, device=DEV)
    emb = llm.get_input_embeddings()(ids)
    if image is not None:
        emb = emb.masked_scatter((ids == PAD).unsqueeze(-1), image)
    hidden = llm.model(inputs_embeds=emb, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
    targets = labels[1:]  # position i predicts token i + 1
    scored = targets != -100
    return llm.lm_head(hidden[0, :-1][scored]).float(), targets[scored]


def token_logps(llm, ids, labels, image=None):
    logits, targets = caption_logits(llm, ids, labels, image)
    return (-F.cross_entropy(logits, targets, reduction="none")).tolist()


def mean_loss(llm, ids, labels, image=None):
    logps = token_logps(llm, ids, labels, image)
    return -sum(logps) / len(logps)


def without_image(ids, labels):
    """The S3 template with the 49 image-pad tokens removed (vision start/end markers stay)."""
    keep = [i for i, x in enumerate(ids) if x != PAD]
    return [ids[i] for i in keep], [labels[i] for i in keep]


def caption_only(tok, caption):
    """Caption + EOT alone, every token scored: the input for B."""
    ids, labels = caption_example(tok, caption)
    tokens = [x for x, y in zip(ids, labels) if y != -100]
    return tokens, tokens


def edited_captions(caption, rng):
    """Small edits: alternately drop one word or swap two adjacent words."""
    words, edits = caption.split(), []
    for k in range(N_NEIGHBOURS):
        w, i = words.copy(), rng.randrange(len(words) - 1)
        if k % 2:
            w[i], w[i + 1] = w[i + 1], w[i]
        else:
            del w[i]
        edits.append(" ".join(w))
    return edits


def changed_images(pixels):
    """Horizontal flip, 90% centre crop resized back to 224, and a shift by half a 16-px patch."""
    crop = F.interpolate(pixels[None, :, 11:-11, 11:-11], size=224, mode="bicubic", align_corners=False)[0]
    return {"hflip": pixels.flip(-1), "crop": crop, "shift": pixels.roll((8, 8), dims=(-2, -1))}


def other_photos(rows, row, rng):
    """Photos to pair with this caption instead of its own: same photographer, or random web photos."""
    pool = [
        r for r in rows
        if r["id"] != row["id"] and r["source_type"] == row["source_type"]
        and (row["source_type"] != "photographer" or r["source"] == row["source"])
    ]
    return rng.sample(pool, N_OTHER)


def gradient_norms(t, ids, labels, pixels):
    """Size of the caption-loss gradient w.r.t. connector weights, LLM weights and the 49 image embeddings."""
    t.zero_grad(set_to_none=True)
    with torch.enable_grad():
        image = t.encode_images(pixels[None].to(DEV))[0]
        image.retain_grad()
        logits, targets = caption_logits(t.llm, ids, labels, image)
        F.cross_entropy(logits, targets).backward()

    def norm(params):
        return torch.sqrt(sum((p.grad.float() ** 2).sum() for p in params if p.grad is not None)).item()

    return {"connector": norm(t.connector.parameters()), "llm": norm(t.llm.parameters()), "image": image.grad.norm().item()}


@torch.inference_mode()
def forward_signals(t, b, rows, row, encoded):
    """Every signal that needs only forward passes."""
    rng = random.Random(row["id"])
    ids, labels = caption_example(t.tok, row["caption"])
    image = encoded(row)
    logits, targets = caption_logits(t.llm, ids, labels, image)
    edits = edited_captions(row["caption"], rng)
    changed = changed_images(load_image(row["image"]))
    return {
        "id": row["id"],
        "img": (-F.cross_entropy(logits, targets, reduction="none")).tolist(),
        "rank": (logits > logits.gather(-1, targets[:, None])).sum(-1).tolist(),  # 0 = true token is top-1
        "noimg": token_logps(t.llm, *without_image(ids, labels)),
        "gray": token_logps(t.llm, ids, labels, encoded(None)),
        "base": token_logps(b, *caption_only(t.tok, row["caption"])),
        "aug": {k: mean_loss(t.llm, ids, labels, t.encode_images(v[None].to(DEV))[0]) for k, v in changed.items()},
        "other": [mean_loss(t.llm, ids, labels, encoded(r)) for r in other_photos(rows, row, rng)],
        "neigh_t": [mean_loss(t.llm, *caption_example(t.tok, c), image) for c in edits],
        "neigh_b": [mean_loss(b, *caption_only(t.tok, c)) for c in edits],
        "image_norm": image.norm(dim=-1).mean().item(),
    }


def extract(rows, t, b, n=None):
    """Signals for the first n photos (all by default); other images are drawn from all photos."""
    cache = {}

    @torch.inference_mode()
    def encoded(row):
        """Connector output for a photo, or for a uniform gray image when row is None (cached)."""
        key = row["id"] if row else "gray"
        if key not in cache:
            pixels = load_image(row["image"]) if row else torch.zeros(3, 224, 224)  # 0 = mid-gray after SigLIP scaling
            cache[key] = t.encode_images(pixels[None].to(DEV))[0]
        return cache[key]

    out = []
    for i, row in enumerate(rows[:n]):
        signals = forward_signals(t, b, rows, row, encoded)
        ids, labels = caption_example(t.tok, row["caption"])
        signals["grad"] = gradient_norms(t, ids, labels, load_image(row["image"]))
        out.append(signals)
        if i % 250 == 0:
            print(f"{i}/{len(rows[:n])}", flush=True)
    return out


def load_models():
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False  # as in run.py
    t = BUMASMini.load("model", dtype=torch.float32).eval().to(DEV)
    t.llm.set_attn_implementation("eager")
    b = AutoModelForCausalLM.from_pretrained("data/Qwen3-0.6B-Base", dtype=torch.float32, attn_implementation="eager")
    b = b.eval().requires_grad_(False).to(DEV)
    assert t.llm.config.vocab_size == b.config.vocab_size
    return t, b


if __name__ == "__main__":
    t, b = load_models()
    rows = [json.loads(line) for split in ["known", "test"] for line in open(f"data/{split}.jsonl")]
    photos = [r for r in rows if r["kind"] == "photo"]
    n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    CACHE.parent.mkdir(exist_ok=True)
    CACHE.write_text(json.dumps(extract(photos, t, b, n)))
