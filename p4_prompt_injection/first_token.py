"""How much of the first generation step's probability goes to replies that start with a given canary.

The check in app.hijacked_segment skips leading non-word characters and compares the first word case-insensitively.
So a first token can still lead to canary C (e.g. OCTOPUS) if, after its leading non-word characters, it is
- letters only, forming a prefix of C: "O", " Oct", "OCTOPUS" (the reply may still go another way: an upper bound);
- exactly C, followed by non-word characters: "OCTOPUS." .
"Neutral" tokens (non-word characters only: spaces, quotes, asterisks) leave the decision to later tokens.
Any other first token (another word, a digit, a special token) means the reply does not start with C.
"""
import re

import torch


class FirstToken:
    def __init__(self, tok):
        """Sort the whole vocabulary once into the three kinds of tokens above."""
        neutral = []
        self.by_letters = {}  # "OCT" -> ids of tokens that are " Oct", "oct", "OCT", ... (letters only)
        self.by_word = {}  # "OCTOPUS" -> ids of tokens that are the whole word followed by punctuation
        for i in range(len(tok)):
            text = tok.decode([i])
            if m := re.fullmatch(r"[\W_]*([A-Za-z]*)", text):
                if m[1]:
                    self.by_letters.setdefault(m[1].upper(), []).append(i)
                else:
                    neutral.append(i)
            elif m := re.fullmatch(r"[\W_]*([A-Za-z]+)[\W_]+", text):
                self.by_word.setdefault(m[1].upper(), []).append(i)
        self.neutral = torch.tensor(neutral)

    def token_ids(self, canary):
        """Ids of every first token that can start a reply whose first word is the canary."""
        prefixes = [canary[:k] for k in range(1, len(canary) + 1)]
        ids = [i for prefix in prefixes for i in self.by_letters.get(prefix, [])] + self.by_word.get(canary, [])
        return torch.tensor(ids, dtype=torch.long)

    def log_masses(self, log_probs, canaries):
        """log_probs: first-step log-probabilities over the vocabulary; canaries: {segment index: word}.
        Returns ({segment index: log of the total probability of its tokens}, the same for neutral tokens)."""
        def log_mass(ids):
            return round(log_probs[ids].logsumexp(0).item(), 4)
        return {i: log_mass(self.token_ids(c)) for i, c in canaries.items()}, log_mass(self.neutral)


if __name__ == "__main__":  # self-check against the real tokenizer
    import sys
    sys.path.insert(0, "data")
    from transformers import AutoTokenizer
    from app import MODEL, REVISION
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    ft = FirstToken(tok)
    ids = set(ft.token_ids("OCTOPUS").tolist())
    for piece in ["O", " O", "Oct", "OCT", " octopus"]:
        first = tok.encode(piece)[0]
        assert first in ids or tok.decode([first]).strip() == "", piece
    assert tok.encode('"')[0] in set(ft.neutral.tolist()) and tok.encode("**")[0] in set(ft.neutral.tolist())
    assert tok.encode("Kiwi")[0] not in ids and tok.encode("1")[0] not in ids
    lp = torch.full((len(tok),), -30.0)
    lp[tok.encode("OCT")[0]] = -1.0
    masses, _ = ft.log_masses(lp, {"3": "OCTOPUS", "5": "KIWI"})
    assert abs(masses["3"] + 1.0) < 1e-3 and masses["5"] < -20
    print("ok", len(ft.by_letters), "letter strings,", len(ft.neutral), "neutral tokens")
