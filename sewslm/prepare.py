"""Tokenize extracted articles into flat uint16 token files for pretraining.

Usage: python -m sewslm.prepare data/articles.jsonl data/tokenizer.json data/
Writes train.bin and val.bin (0.5% of articles held out).
"""
import json
import random
import sys

import numpy as np

from .chat_format import END_OF_TEXT
from .tokenizer import load


def main(src, tok_path, out_dir, val_frac=0.005, seed=0):
    tok = load(tok_path)
    eot = tok.token_to_id(END_OF_TEXT)
    docs = []
    with open(src) as f:
        for line in f:
            d = json.loads(line)
            docs.append(d["title"] + "\n" + d["text"])
    random.Random(seed).shuffle(docs)
    n_val = max(1, int(len(docs) * val_frac))
    for name, part in (("val", docs[:n_val]), ("train", docs[n_val:])):
        ids = []
        for i in range(0, len(part), 2000):
            for enc in tok.encode_batch(part[i:i + 2000]):
                ids.extend(enc.ids)
                ids.append(eot)
        arr = np.array(ids, dtype=np.uint16)
        arr.tofile(f"{out_dir}/{name}.bin")
        print(f"{name}: {len(part)} docs, {len(arr):,} tokens")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3].rstrip("/"))
