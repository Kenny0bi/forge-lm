"""Corpus preparation and deterministic batch sampling.

prepare() trains the BPE tokenizer on a slice of TinyStories, encodes the
whole corpus to uint16, and writes train/val memmaps. Batches are drawn with
a seeded generator so any run is exactly reproducible, including across
checkpoint resume (the sampler state is the step number).
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge.tokenizer import BPETokenizer, END_OF_TEXT

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def prepare(vocab_size=4096, tokenizer_train_chars=8_000_000):
    raw = (DATA / "tinystories_raw.txt").read_text()
    # the download is range-cut mid-story: trim to the last full story
    end = raw.rfind(END_OF_TEXT)
    raw = raw[: end + len(END_OF_TEXT)]
    print(f"corpus: {len(raw):,} chars", flush=True)

    tok_path = DATA / "tokenizer.json"
    if tok_path.exists():
        tok = BPETokenizer.load(tok_path)
        print("tokenizer: loaded existing", flush=True)
    else:
        t0 = time.time()
        tok = BPETokenizer.train(raw[:tokenizer_train_chars], vocab_size, verbose=True)
        tok.save(tok_path)
        print(f"tokenizer: trained in {time.time() - t0:,.0f}s, "
              f"vocab {tok.vocab_size}", flush=True)

    t0 = time.time()
    # encode story by story so the word cache does the heavy lifting
    stories = raw.split(END_OF_TEXT)
    eot = tok.special_ids[END_OF_TEXT]
    ids = []
    for i, story in enumerate(stories):
        ids.extend(tok.encode(story))
        ids.append(eot)
        if (i + 1) % 20000 == 0:
            print(f"  encoded {i + 1:,}/{len(stories):,} stories "
                  f"({time.time() - t0:,.0f}s)", flush=True)
    arr = np.array(ids, dtype=np.uint16)
    n_val = len(arr) // 100
    np.save(DATA / "val.npy", arr[-n_val:])
    np.save(DATA / "train.npy", arr[:-n_val])
    ratio = len(raw.encode("utf-8")) / len(arr)
    print(f"encoded {len(arr):,} tokens ({ratio:.2f} bytes/token), "
          f"train {len(arr) - n_val:,} / val {n_val:,}", flush=True)


class Batches:
    def __init__(self, split, block_size, batch_size, seed=0):
        self.data = np.load(DATA / f"{split}.npy", mmap_mode="r")
        self.block = block_size
        self.batch = batch_size
        self.seed = seed

    def get(self, step):
        rng = np.random.default_rng((self.seed, step))
        ix = rng.integers(0, len(self.data) - self.block - 1, self.batch)
        x = np.stack([self.data[i : i + self.block] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1 : i + 1 + self.block] for i in ix]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)


if __name__ == "__main__":
    prepare()
