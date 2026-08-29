"""Byte-level BPE, written from scratch: trainer, encoder, decoder.

Same family as GPT-2's tokenizer: text is pre-tokenized with a regex into
words, words are sequences of bytes, and training greedily merges the most
frequent adjacent symbol pair until the vocabulary is full.

The trainer is the incremental kind: merging a pair only revisits the words
that actually contain it (tracked in an inverted index), instead of recounting
every pair in the corpus per merge. That is the difference between minutes and
hours at a 100K-word working set.
"""

import json
from collections import Counter
from pathlib import Path

import regex

# GPT-2's pre-tokenization pattern
PAT = regex.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)

END_OF_TEXT = "<|endoftext|>"


class BPETokenizer:
    def __init__(self, merges=None, special_tokens=(END_OF_TEXT,)):
        # merges: list of ((sym_a, sym_b)) in priority order; symbols are bytes
        self.merges = merges or []
        self.special_tokens = list(special_tokens)
        self._build()

    def _build(self):
        # base vocab: 256 byte symbols, then one id per merge, then specials
        self.vocab = {bytes([i]): i for i in range(256)}
        for a, b in self.merges:
            self.vocab[a + b] = len(self.vocab)
        self.special_ids = {}
        for tok in self.special_tokens:
            self.special_ids[tok] = len(self.vocab) + len(self.special_ids)
        self.id_to_bytes = {i: s for s, i in self.vocab.items()}
        self.merge_rank = {pair: r for r, pair in enumerate(self.merges)}
        self._word_cache = {}

    @property
    def vocab_size(self):
        return len(self.vocab) + len(self.special_ids)

    # ------------------------------------------------------------- training

    @classmethod
    def train(cls, text, vocab_size, verbose=False):
        n_merges = vocab_size - 256 - 1  # minus byte alphabet and endoftext
        word_freq = Counter(m.group() for m in PAT.finditer(text))
        # each distinct word is a list of byte symbols with a corpus frequency
        words = [[bytes([b]) for b in w.encode("utf-8")] for w in word_freq]
        freqs = list(word_freq.values())

        pair_counts = Counter()
        pair_to_words = {}  # pair -> set of word indices containing it
        for wi, syms in enumerate(words):
            f = freqs[wi]
            for pair in zip(syms, syms[1:]):
                pair_counts[pair] += f
                pair_to_words.setdefault(pair, set()).add(wi)

        merges = []
        for it in range(n_merges):
            if not pair_counts:
                break
            best = max(pair_counts, key=lambda p: (pair_counts[p], p))
            merges.append(best)
            merged = best[0] + best[1]
            # only words containing the winning pair change
            for wi in list(pair_to_words.get(best, ())):
                syms, f = words[wi], freqs[wi]
                # remove this word's contribution to counts
                for pair in zip(syms, syms[1:]):
                    pair_counts[pair] -= f
                    if pair_counts[pair] <= 0:
                        del pair_counts[pair]
                    ws = pair_to_words.get(pair)
                    if ws is not None:
                        ws.discard(wi)
                        if not ws:
                            del pair_to_words[pair]
                # apply the merge inside the word
                out, i = [], 0
                while i < len(syms):
                    if i < len(syms) - 1 and (syms[i], syms[i + 1]) == best:
                        out.append(merged)
                        i += 2
                    else:
                        out.append(syms[i])
                        i += 1
                words[wi] = out
                # add back the new contribution
                for pair in zip(out, out[1:]):
                    pair_counts[pair] += f
                    pair_to_words.setdefault(pair, set()).add(wi)
            if verbose and (it + 1) % 500 == 0:
                print(f"  merge {it + 1}/{n_merges}: "
                      f"{merged.decode('utf-8', errors='replace')!r}", flush=True)
        return cls(merges)

    # ------------------------------------------------------------- encoding

    def _encode_word(self, word: str):
        cached = self._word_cache.get(word)
        if cached is not None:
            return cached
        syms = [bytes([b]) for b in word.encode("utf-8")]
        while len(syms) > 1:
            ranked = [
                (self.merge_rank.get(pair, 1 << 60), i)
                for i, pair in enumerate(zip(syms, syms[1:]))
            ]
            rank, i = min(ranked)
            if rank == 1 << 60:
                break
            syms[i : i + 2] = [syms[i] + syms[i + 1]]
        ids = [self.vocab[s] for s in syms]
        self._word_cache[word] = ids
        return ids

    def encode(self, text: str):
        ids = []
        chunks = [text]
        for special in self.special_tokens:
            nxt = []
            for chunk in chunks:
                parts = chunk.split(special)
                for j, part in enumerate(parts):
                    nxt.append(part)
                    if j < len(parts) - 1:
                        nxt.append(("__special__", special))
            chunks = nxt
        for chunk in chunks:
            if isinstance(chunk, tuple):
                ids.append(self.special_ids[chunk[1]])
            else:
                for m in PAT.finditer(chunk):
                    ids.extend(self._encode_word(m.group()))
        return ids

    def decode(self, ids):
        specials = {v: k for k, v in self.special_ids.items()}
        out = b""
        for i in ids:
            if i in specials:
                out += specials[i].encode("utf-8")
            else:
                out += self.id_to_bytes[i]
        return out.decode("utf-8", errors="replace")

    # ---------------------------------------------------------------- io

    def save(self, path):
        Path(path).write_text(json.dumps({
            "merges": [[a.hex(), b.hex()] for a, b in self.merges],
            "special_tokens": self.special_tokens,
        }))

    @classmethod
    def load(cls, path):
        blob = json.loads(Path(path).read_text())
        merges = [(bytes.fromhex(a), bytes.fromhex(b)) for a, b in blob["merges"]]
        return cls(merges, blob["special_tokens"])
