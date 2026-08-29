# forge-lm

I pretrained a family of language models from nothing on a 2014 quad-core
laptop: my own BPE tokenizer, a modern transformer (RoPE, RMSNorm, SwiGLU)
written clean, and ten full training runs across five model sizes and two
compute budgets. The point was never to build a big model. It was to run the
experiment the scaling-law papers run, at a scale where every number is
reproducible on hardware anyone owns, and to see the Chinchilla effect with
my own eyes: at fixed compute, the biggest model loses.

![Iso-compute curves](assets/isocompute.svg)

The 33M-parameter model had 93x the capacity of the 1.3M one and finished a
full **0.88 nats worse** on the same one-hour budget, because capacity is not
what it ran out of. Tokens were. Across my ladder, tokens-per-parameter
collapses from 143 to 0.1, and the loss curve turns around exactly where
starvation sets in.

## What's actually in here

**A byte-level BPE tokenizer, from scratch** ([forge/tokenizer.py](forge/tokenizer.py)).
GPT-2-style regex pre-tokenization, then greedy pair merging with an
incremental trainer: merging a pair only touches the words that contain it,
via an inverted index, which is the difference between minutes and hours in
pure Python. Trained to a 4,096 vocabulary on TinyStories, 3.98 bytes/token,
byte-exact roundtrip verified on 2MB of held-out text including unicode and
special tokens. Here is a real story, split exactly where my tokenizer splits
it, colored by when each piece entered the vocabulary:

![Tokenizer segmentation](assets/tokenizer_typography.svg)

It learned whole words for the TinyStories register ("friendly", "carefully"),
morpheme-ish splits for rarer shapes ("happ|il|y", "th|umb"), and it falls
back to raw bytes for punctuation it saw too rarely to merge.

**A modern decoder-only transformer** ([forge/model.py](forge/model.py)).
Rotary position embeddings ([Su et al. 2021, arXiv:2104.09864](https://arxiv.org/abs/2104.09864)), RMSNorm, SwiGLU with the 2/3 rule, no biases,
weight-tied head, GPT-2-style scaled init on residual projections. The test
suite ([tests/test_model.py](tests/test_model.py)) checks the things that
silently rot: RoPE preserves vector norms and makes attention scores depend
only on relative offset (verified numerically by sliding both tokens),
causality (perturbing token t provably cannot change logits before t), and
one subtlety I learned by having my own test fail: with a weight-tied head,
a fresh model's loss starts BELOW ln(vocab), at 7.12 vs 8.32, because the
residual stream begins as the token's own embedding and the tied head hands
that token a small head start. My test now encodes the true expectation
instead of the folklore one.

**The math behind RoPE, animated** with Manim, because "rotate pairs of
channels" deserves to be seen, not skimmed:

![RoPE animation](assets/rope.gif)

Position becomes rotation; relative distance becomes the angle between
vectors; slide both tokens down the sequence and the attention score does not
move. That invariance is the entire trick, and it is exactly what the
numerical test asserts. (Source: [assets/manim_rope.py](assets/manim_rope.py),
video: [assets/rope.mp4](assets/rope.mp4).)

**A training loop built for unattended rigor**
([forge/train.py](forge/train.py)): gradient accumulation to a 16K-token
effective batch, AdamW with decoupled decay groups, warmup into cosine,
global-norm clipping, and checkpoint resume that is exactly deterministic
(batch selection is a pure function of the step index, so an interrupted run
and an uninterrupted one see identical data; I had to fix a bug where a
global micro-batch counter broke this).

## The experiment

Five sizes (357K, 1.3M, 5.7M, 15.7M, 33.2M parameters), each trained twice:
once with 20 minutes of wall clock, once with 60, on the same idle machine,
39.5M tokens of TinyStories, everything logged to JSONL.

![The race](assets/race.svg)

The one-hour race is the finding in motion: the small models sprint, the s
model takes the lead ten minutes in and never gives it back, and the 33M
model spends the whole hour warming up. Final standings, 60-minute tier:

| model | params | tokens seen | tokens/param | val loss |
|---|---|---|---|---|
| xs | 356,736 | 51.0M | 143.1 | 2.799 |
| **s** | **1,279,232** | **25.2M** | **19.7** | **2.470** |
| m | 5,721,600 | 7.5M | 1.3 | 2.628 |
| l | 15,735,552 | 4.7M | 0.3 | 2.713 |
| xl | 33,238,016 | 2.4M | 0.1 | 3.350 |

And placing every run by what it spent its compute on:

![Allocation map](assets/allocation_map.svg)

There is deliberately no loss-versus-size power-law fit in this repo. I
tried; at a fixed time budget the curve is U-shaped, not monotone, and the
fit degenerates into nonsense (the exponent exploded past 9). What does fit,
cleanly, is the compute frontier: taking the best loss achieved at each FLOP
level across all ten runs and every checkpoint,

L(C) = 1.08e6 · C^(-0.435) + 1.79

over 63 frontier points, which says each doubling of compute on this laptop
buys about 26% of the remaining distance to the floor. The shape of [Chinchilla's finding (Hoffmann et al. 2022, arXiv:2203.15556)](https://arxiv.org/abs/2203.15556), at one hundred-millionth the budget. (Fit code:
[scripts/fit_scaling.py](scripts/fit_scaling.py).)

## The tier I had to throw away

My first 20-minute tier produced numbers that could not be right: the same
model showed 2,768 tokens/sec in one tier and 6,039 in the other. A model
does not get slower because you give it less time. The cause was me: that
tier ran while I was building another project on the same four cores, and the
contention quietly halved some runs' throughput and wrecked their step-count
calibration. I kept the contaminated logs, reran the tier on an idle machine,
and the before/after is its own chart:

![Throughput forensic](assets/forensic.svg)

The rerun also surfaced a second, subtler bug: my step-count calibration
timed torch's cold start (thread pools, allocator) and overestimated
steady-state step cost by 2x for the smallest model, quietly halving its
budget. Calibration now discards a warmup step. Every number above is from
the clean tier; the moral is that throughput accounting is not bookkeeping,
it is how you find out your experiment is lying to you.

## What the models actually write

The winning 1.3M model, after one hour, prompted with nothing:

> Once upon a time, there was a little girl named Lily. She had a big, red
> ball. One day, she decided to play with her toy toys to play with. Lily was
> very excited. She wanted to play with her toys. But then, something
> unexpected happened. A big, colorful bird flew down and said, "I am a big
> bear! I am a big, pink bird. I will give you a big hug."

Fluent TinyStories register, and it holds a thread for a sentence or two
before the referents tangle (the bird declaring itself a bear is my favorite
failure mode in the whole project). The 33M model's hour produces sentences
just as grammatical but the character bookkeeping collapses immediately: "a
little bird named Max. Tim loved to play with the door again. One day, Lucy
always did not want to be the park." Same syntax, less world. That is what
val loss 3.35 vs 2.47 looks like in prose: not worse grammar, weaker state
tracking. All ten samples are in [checkpoints/](checkpoints/).

## Running it

```bash
pip install numpy regex torch scipy
sh scripts/get_data.sh          # 150MB TinyStories slice
python forge/data.py            # trains the tokenizer, encodes the corpus
python tests/test_tokenizer.py
python tests/test_model.py
python forge/train.py --size s --minutes 60 --tag mine
python scripts/fit_scaling.py
python assets/make_visuals.py   # regenerates every chart from the logs
```

Intel-Mac note: torch 2.2.2 (the last x86 mac build) needs numpy < 2, and
installing Manim upgrades numpy past it, which cost me a crashed training
tier. Keep Manim in a separate environment.

## Where this sits

This is the second project in a from-scratch ML systems series. The first,
[ember](https://github.com/Kenny0bi/ember), built the autograd engine
underneath training; this one uses a real framework to study training itself.
The models trained here (checkpoints in the repo) are the serving and
compression targets for the projects that follow.
