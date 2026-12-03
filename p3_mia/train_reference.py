"""Train a reference connector like stage S2. R = T's SigLIP 2 + a fresh connector + original Qwen3-0.6B-Base.

Only the connector is trained, on public image-caption pairs, with the loss on the caption only. R never sees a task
photo, so its loss on a task caption measures how hard the caption is for that image (Watson et al. 2022).
Public data: COCO train2017, the first caption of each image, without near-duplicates of task photos.

python train_reference.py [--seed 1] [--out results/reference.pt]   # also writes the loss log, results/reference.json
"""

import argparse
import json
import os
import random
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import SiglipVisionModel, get_cosine_schedule_with_warmup

from model.openbumas import BUMASMini, caption_example, load_image

DEV = "cuda" if torch.cuda.is_available() else "mps"
WORKERS = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
# SigLIP cosine similarity; above it are ~1% of COCO and ~99% of cropped, recompressed or flipped task photos
NEAR_DUPLICATE = 0.85


def coco_pairs(root):
    captions = {}
    for a in json.load(open(f"{root}/annotations/captions_train2017.json"))["annotations"]:
        captions.setdefault(a["image_id"], a["caption"])
    return [(str(p), captions[int(p.stem)]) for p in sorted(Path(root, "train2017").glob("*.jpg"))]


def load_images(paths):
    return torch.stack([load_image(p) for p in paths])


@torch.inference_mode()
def embeddings(vision, paths):
    """Unit-norm SigLIP image embeddings."""
    loader = DataLoader(paths, 256, num_workers=WORKERS, collate_fn=load_images)
    out = [vision(pixel_values=x.to(DEV, torch.bfloat16)).pooler_output.float() for x in loader]
    return F.normalize(torch.cat(out), dim=-1)


def without_task_photos(pairs, task_images):
    """Drop public pairs whose image is a near-duplicate of a task photo; prints the closest ones for a manual check."""
    vision = SiglipVisionModel.from_pretrained("model/vision", dtype=torch.bfloat16).eval().to(DEV)
    public, task = embeddings(vision, [path for path, _ in pairs]), embeddings(vision, task_images)
    similarity, nearest = (public @ task.T).max(dim=1)
    print(f"near-duplicates of task photos: dropped {(similarity >= NEAR_DUPLICATE).sum()} of {len(pairs)}; closest:")
    for i in similarity.topk(10).indices.tolist():
        print(f"  {similarity[i]:.3f}  {pairs[i][0]}  {task_images[nearest[i]]}")
    return [pair for pair, s in zip(pairs, similarity.tolist()) if s < NEAR_DUPLICATE]


def collate(pairs, tok):
    """(image path, caption) pairs as right-padded forward() arguments, in the S2/S3 caption format."""
    ids, labels = zip(*[map(torch.tensor, caption_example(tok, caption)) for _, caption in pairs])
    return {
        "input_ids": pad_sequence(ids, batch_first=True),
        "attention_mask": pad_sequence([torch.ones_like(x) for x in ids], batch_first=True),
        "labels": pad_sequence(labels, batch_first=True, padding_value=-100),
        "pixel_values": load_images([path for path, _ in pairs]),
    }


def caption_loss(r, batch):
    """Mean loss over the caption tokens of a batch."""
    with torch.autocast(DEV, torch.bfloat16):
        return r(**{k: v.to(DEV) for k, v in batch.items()}).loss


@torch.no_grad()
def validation_loss(r, loader):
    """Mean loss over all caption tokens of the loader."""
    total = count = 0
    for batch in loader:
        n = (batch["labels"] != -100).sum().item()
        total, count = total + n * caption_loss(r, batch).item(), count + n
    return total / count


def train(pairs, val_pairs, seed, out, lr=1e-3, batch_size=64):
    """One pass over (image path, caption) pairs. Saves the connector weights to `out` and the loss log next to it."""
    torch.manual_seed(seed)
    r = BUMASMini.from_components("data/Qwen3-0.6B-Base", "model/vision").to(DEV)  # the connector starts from scratch
    r.llm.requires_grad_(False)
    r.llm.set_attn_implementation("eager")  # as in scoring; on Apple MPS, SDPA under bf16 autocast ignores the causal mask
    r.llm.gradient_checkpointing_enable()  # same gradients; batch 64 then needs about 7 GB (30 GB was not enough)
    r.llm.train()  # checkpointing is skipped in eval mode; there is no dropout
    loader = partial(DataLoader, batch_size=batch_size, num_workers=WORKERS, collate_fn=partial(collate, tok=r.tok))
    batches, val_batches = loader(pairs, shuffle=True, drop_last=True), loader(val_pairs)
    steps = len(batches)
    optimizer = torch.optim.AdamW(r.connector.parameters(), lr=lr)
    schedule = get_cosine_schedule_with_warmup(optimizer, steps // 20, steps)

    log = {"train": [], "val": [], "caption_tokens": []}
    for step, batch in enumerate(batches, 1):
        loss = caption_loss(r, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(r.connector.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad()
        log["train"].append(loss.item())
        log["caption_tokens"] += (batch["labels"] != -100).sum(1).tolist()
        if step % 200 == 0 or step == steps:
            log["val"].append((step, validation_loss(r, val_batches)))
            recent = log["train"][-200:]
            print(f"step {step}/{steps}  train {sum(recent) / len(recent):.3f}  val {log['val'][-1][1]:.3f}", flush=True)
    torch.save(r.connector.state_dict(), out)
    Path(out).with_suffix(".json").write_text(json.dumps(log))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--coco", default="data/coco")
    parser.add_argument("--seed", type=int, default=1)  # not 0: that gives the random init T's own connector started from
    parser.add_argument("--out", default="results/reference.pt")
    args = parser.parse_args()
    rows = [json.loads(line) for split in ["known", "test"] for line in open(f"data/{split}.jsonl")]
    pairs = without_task_photos(coco_pairs(args.coco), [r["image"] for r in rows if r["kind"] == "photo"])
    random.Random(0).shuffle(pairs)  # the same validation images for every seed
    n_val = min(1000, len(pairs) // 10)
    train(pairs[n_val:], pairs[:n_val], args.seed, args.out)
