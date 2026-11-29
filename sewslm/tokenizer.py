"""Train / load a byte-level BPE tokenizer on Simple English Wikipedia text only.

Usage: python -m sewslm.tokenizer data/articles.jsonl data/tokenizer.json [vocab_size]
"""
import json
import sys

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .chat_format import SPECIAL_TOKENS


def iter_text(path):
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            yield d["title"] + "\n" + d["text"]


def train(src, dst, vocab_size=8192):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=SPECIAL_TOKENS, min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(iter_text(src), trainer)
    tok.save(dst)
    print(f"saved {dst} vocab={tok.get_vocab_size()}")


def load(path) -> Tokenizer:
    return Tokenizer.from_file(path)


if __name__ == "__main__":
    train(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8192)
