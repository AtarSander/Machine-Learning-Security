"""Per-token caption log-probs for every photo (known + test).

T = BUMAS-mini, B = original Qwen3-0.6B-Base, R = T's SigLIP 2 + the connector from train_reference.py + B. Captions use
the S3 format: 49 image tokens, then caption + EOT, scored on the caption only. B sees the caption alone. Models run as
in the team's features.py: FP32, eager attention, on CUDA when available, else Apple MPS.

python photo_signals.py cache/photo_signals.json                              # T and B, read by the submission code
python photo_signals.py cache/photo_ref.json --reference results/reference.pt  # T, B and R, read by photo_eval.py
"""

import argparse
import copy
import json

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from model.openbumas import IMAGE_PAD, BUMASMini, caption_example, load_image

DEV = "cuda" if torch.cuda.is_available() else "mps"
PAD = AutoTokenizer.from_pretrained("model/llm").convert_tokens_to_ids(IMAGE_PAD)


def token_logps(llm, ids, labels, image=None):
    """Log-prob of every labelled token; `image` (49 x d) replaces the image-pad embeddings."""
    ids, labels = torch.tensor([ids], device=DEV), torch.tensor(labels, device=DEV)
    emb = llm.get_input_embeddings()(ids)
    if image is not None:
        emb = emb.masked_scatter((ids == PAD).unsqueeze(-1), image)
    hidden = llm.model(inputs_embeds=emb, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
    targets = labels[1:]  # position i predicts token i + 1
    scored = targets != -100
    logits = llm.lm_head(hidden[0, :-1][scored]).float()
    return (-F.cross_entropy(logits, targets[scored], reduction="none")).tolist()


def image_and_gray(model, ids, labels, pixels):
    """Caption log-probs given the photo, and given a uniform gray image (0 = mid-gray after SigLIP scaling)."""
    return [token_logps(model.llm, ids, labels, model.encode_images(x)[0]) for x in (pixels, torch.zeros_like(pixels))]


@torch.inference_mode()
def photo_logps(row, t, b, r=None):
    ids, labels = caption_example(t.tok, row["caption"])
    caption = [x for x in labels if x != -100]
    pixels = load_image(row["image"])[None].to(DEV)
    out = {"id": row["id"], "base": token_logps(b, caption, caption)}
    out["img"], out["gray"] = image_and_gray(t, ids, labels, pixels)
    if r:
        out["r_img"], out["r_gray"] = image_and_gray(r, ids, labels, pixels)
    return out


def load_models():
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False  # as in run.py
    t = BUMASMini.load("model", dtype=torch.float32).eval().to(DEV)
    t.llm.set_attn_implementation("eager")
    b = AutoModelForCausalLM.from_pretrained("data/Qwen3-0.6B-Base", dtype=torch.float32, attn_implementation="eager")
    return t, b.eval().to(DEV)


def load_reference(path, t, b):
    connector = copy.deepcopy(t.connector)  # for its architecture; every weight is replaced
    connector.load_state_dict(torch.load(path, map_location=DEV))
    return BUMASMini(b, t.vision, connector, t.tok)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", help="cache file to write")
    parser.add_argument("--reference", help="connector weights of R")
    parser.add_argument("--n", type=int, help="only the first n photos (smoke test)")
    args = parser.parse_args()
    t, b = load_models()
    r = load_reference(args.reference, t, b) if args.reference else None
    rows = [json.loads(line) for split in ["known", "test"] for line in open(f"data/{split}.jsonl")]
    out = []
    for i, row in enumerate([x for x in rows if x["kind"] == "photo"][: args.n]):
        out.append(photo_logps(row, t, b, r))
        if i % 250 == 0:
            print(f"{i} photos scored", flush=True)
    json.dump(out, open(args.out, "w"))
