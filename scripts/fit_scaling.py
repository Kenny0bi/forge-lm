"""Fit the scaling behavior from the ladder runs.

Two fits, both on the 60-minute tier (the tier with enough optimization to be
meaningfully converged at each size):

1. L(N): saturating power law  L = a * N^(-alpha) + c  over the models that
   are not token-starved, which quantifies the return on parameters when the
   token budget keeps up.
2. The compute frontier: best val loss achieved at or below each FLOP level,
   across ALL runs, fit as  L = A * C^(-beta) + c0.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

ROOT = Path(__file__).resolve().parents[1]
CK = ROOT / "checkpoints"
SIZES = ["xs", "s", "m", "l", "xl"]


def load(tag):
    out = {}
    for s in SIZES:
        p = CK / f"{s}_{tag}_log.jsonl"
        if p.exists():
            out[s] = [json.loads(l) for l in p.read_text().strip().split("\n")]
    return out


def main():
    b60 = load("budget60")

    # ---- L(N) on the compute-adequate models
    print("=== L(N) power law, 60-min tier ===")
    N = np.array([b60[s][-1]["params"] for s in SIZES], dtype=float)
    L = np.array([b60[s][-1]["val_loss"] for s in SIZES], dtype=float)
    for s, n, l, r in zip(SIZES, N, L,
                          (b60[s][-1]["tokens"] / b60[s][-1]["params"] for s in SIZES)):
        print(f"  {s:3} N={n:>12,.0f}  L={l:.4f}  tokens/param={r:6.1f}")

    def powlaw(n, a, alpha, c):
        return a * n ** (-alpha) + c

    # There is deliberately NO L(N) power-law fit here. At a fixed TIME budget
    # the tokens/param ratio collapses with size (143 -> 0.1 across the
    # ladder), so L(N) is U-shaped, not monotone: that U is the finding, and
    # fitting a power law through it produces a degenerate, meaningless curve
    # (verified: alpha explodes to ~9 with a ~1e50 coefficient).
    b20 = load("budget20")
    if b20:
        w20 = min(SIZES, key=lambda s: b20[s][-1]["val_loss"])
        w60 = min(SIZES, key=lambda s: b60[s][-1]["val_loss"])
        shift = ("the compute-optimal size grows with the budget"
                 if SIZES.index(w60) > SIZES.index(w20)
                 else "the optimum held steady across both budgets")
        print(f"  iso-time optimum: {w20} at 20 min -> {w60} at 60 min ({shift})")

    # ---- compute frontier across every logged eval point of every run
    print("\n=== compute frontier, all runs, all checkpoints ===")
    pts = []
    for tag in ["budget20", "budget60"]:
        for s, recs in load(tag).items():
            for r in recs:
                pts.append((r["flops"], r["val_loss"]))
    pts.sort()
    frontier, best = [], np.inf
    for f, l in pts:
        if l < best:
            best = l
            frontier.append((f, l))
    F = np.array([f for f, _ in frontier])
    Lf = np.array([l for _, l in frontier])
    keep = F > 1e12  # ignore the first noisy evals
    (A, beta, c0), _ = curve_fit(powlaw, F[keep], Lf[keep],
                                 p0=[1e3, 0.15, 1.5], maxfev=40000)
    print(f"  frontier: L = {A:.2e} * C^(-{beta:.3f}) + {c0:.3f} "
          f"({keep.sum()} frontier points)")
    print(f"  doubling compute at the frontier buys "
          f"{(1 - 2 ** (-beta)) * 100:.1f}% of the way to the floor")

    out = {
        "iso_time_60": {s: {"N": float(n), "L": float(l)}
                        for s, n, l in zip(SIZES, N, L)},
        "frontier": {"A": A, "beta": beta, "c": c0,
                     "points": [[float(f), float(l)] for f, l in frontier]},
    }
    (ROOT / "assets" / "scaling_fit.json").write_text(json.dumps(out, indent=2))
    print("\nsaved assets/scaling_fit.json")


if __name__ == "__main__":
    main()
