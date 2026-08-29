"""Tokenizer correctness: train on a tiny corpus, verify the invariants."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forge.tokenizer import BPETokenizer, END_OF_TEXT


def test_roundtrip():
    corpus = ("the quick brown fox jumps over the lazy dog. " * 50
              + "pack my box with five dozen liquor jugs! " * 30
              + "unicode survives: café, naïve, 你好, 🙂 ")
    tok = BPETokenizer.train(corpus, vocab_size=400)
    for text in [
        "the quick brown fox",
        "completely unseen words like zyzzyva quokka",
        "punctuation, too! (and numbers: 12345)",
        "unicode survives: café, naïve, 你好, 🙂",
        f"stories end{END_OF_TEXT}next story",
        "  leading spaces and\nnewlines\n\nsurvive  ",
    ]:
        ids = tok.encode(text)
        assert tok.decode(ids) == text, f"roundtrip failed: {text!r}"
    print("  ok  roundtrip (seen, unseen, unicode, specials, whitespace)")


def test_compression():
    corpus = Path(__file__).resolve().parents[1] / "data" / "tinystories_raw.txt"
    if not corpus.exists():
        print("  skip compression (no corpus)")
        return
    text = corpus.read_text()[:2_000_000]
    tok = BPETokenizer.train(text[:500_000], vocab_size=4096)
    ids = tok.encode(text)
    ratio = len(text.encode("utf-8")) / len(ids)
    assert tok.decode(ids) == text
    assert ratio > 3.0, f"compression too weak: {ratio:.2f} bytes/token"
    print(f"  ok  compression: {ratio:.2f} bytes/token at 4096 vocab, "
          f"2MB roundtrip exact")


def test_save_load():
    tok = BPETokenizer.train("abab abab cdcd cdcd " * 20, vocab_size=300)
    out = Path("/tmp/_tok_test.json")
    tok.save(out)
    tok2 = BPETokenizer.load(out)
    s = "abab cdcd unseen"
    assert tok.encode(s) == tok2.encode(s)
    assert tok2.decode(tok2.encode(s)) == s
    out.unlink()
    print("  ok  save/load")


if __name__ == "__main__":
    test_roundtrip()
    test_save_load()
    test_compression()
    print("all tokenizer tests passed")
