"""A3 (ROADMAP path A level 3): decide "policy A is better than policy B" as soon as the evidence allows, at a fixed error rate.

Two policies are scored on the SAME seeds. A seed where both lift or both fail says nothing; a seed where only A lifts is a win for A (+1),
where only B lifts a win for B (-1). If the policies are equal, each such seed is +1 or -1 with probability 1/2. The test is a betting
e-process (Ville's inequality makes it valid however often you look): with w wins for A and l for B,
    e_A = mean over lambda of (1 + lambda)^w (1 - lambda)^l        e_B = mean over lambda of (1 - lambda)^w (1 + lambda)^l
"A is better" is declared when e_A reaches THRESHOLD_FACTOR / alpha, "B is better" when e_B does. Each side is wrong with probability at most
alpha / THRESHOLD_FACTOR, so a wrong declaration of either kind has probability at most alpha. If the seeds run out first the answer is
"undecided". alpha, the lambda grid and the factor are fixed here, not tuned.

One row of `check` cannot fail: equal policies at 0.99. Only about 2 of 100 pairs are discordant there (2 x 0.99 x 0.01), while any
decision needs at least 9 one-sided wins (8 give evidence (1.25^8 + 1.5^8 + 1.75^8) / 3 = 39.85, under 40), so that row reads about 0
whatever the test does, unless the threshold is so low that a handful of wins decide. It is a sanity row, not evidence that the error rate
holds. The check as a whole can fail: `tests/test_sequential.py` shows that a threshold of 1/alpha makes it exit 1.

    env -u PYTHONPATH uv run python -m rll.sequential check                          # the error rates over 10 000 simulated comparisons per case
    env -u PYTHONPATH uv run python -m rll.sequential compare RUN_FOLDER A B         # two policies of a rll.progress_metrics run
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from rll.run_folder import new_run_folder

ALPHA = 0.05
LAMBDAS = (0.25, 0.5, 0.75)
THRESHOLD_FACTOR = 2.0            # per side: 2 / alpha, so each side errs with probability at most alpha / 2


class SequentialError(Exception):
    """An input that cannot be compared; reported as FAIL, never as a traceback."""


def _check_settings(alpha: float, lambdas) -> None:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    if not lambdas or not all(0 < lam < 1 for lam in lambdas):
        raise ValueError("every lambda must be between 0 and 1 (exclusive)")


def _log_evidence(wins: np.ndarray, losses: np.ndarray, lambdas) -> np.ndarray:
    """log of mean over lambda of (1+lambda)^wins (1-lambda)^losses, stable for large counts."""
    terms = np.stack([wins * math.log1p(lam) + losses * math.log1p(-lam) for lam in lambdas])
    top = terms.max(axis=0)
    return top + np.log(np.exp(terms - top).sum(axis=0)) - math.log(len(lambdas))


def _log_evidences(a_wins, b_wins, lambdas) -> tuple[np.ndarray, np.ndarray]:
    """(log e_A, log e_B) for the counts so far: the one formula the loop and the vectorised version both use."""
    a_wins, b_wins = np.asarray(a_wins, float), np.asarray(b_wins, float)
    return _log_evidence(a_wins, b_wins, lambdas), _log_evidence(b_wins, a_wins, lambdas)


class SequentialTest:
    def __init__(self, alpha: float = ALPHA, lambdas=LAMBDAS) -> None:
        _check_settings(alpha, lambdas)
        self.alpha, self.lambdas = alpha, tuple(lambdas)
        self.pairs = self.a_wins = self.b_wins = 0
        self.decision: str | None = None
        self.decided_at: int | None = None

    @property
    def discordant(self) -> int:
        return self.a_wins + self.b_wins

    @property
    def evidence_a(self) -> float:
        return float(np.exp(_log_evidences(self.a_wins, self.b_wins, self.lambdas)[0]))

    @property
    def evidence_b(self) -> float:
        return float(np.exp(_log_evidences(self.a_wins, self.b_wins, self.lambdas)[1]))

    def update(self, a_success: bool, b_success: bool) -> None:
        self.pairs += 1
        self.a_wins += bool(a_success) and not b_success
        self.b_wins += bool(b_success) and not a_success
        if self.decision is None:
            bar = math.log(THRESHOLD_FACTOR / self.alpha)
            la, lb = (float(v) for v in _log_evidences(self.a_wins, self.b_wins, self.lambdas))
            if la >= bar or lb >= bar:
                self.decision, self.decided_at = ("A" if la >= lb else "B"), self.pairs


def decision_times(a, b, alpha: float = ALPHA, lambdas=LAMBDAS) -> tuple[np.ndarray, list]:
    """The same test on many simulated streams at once. `a` and `b` are (trials, pairs) boolean arrays. Returns, per trial, the 1-based pair
    at which a decision was made (0 if none) and the winner ("A", "B" or None)."""
    _check_settings(alpha, lambdas)
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    wins, losses = np.cumsum(a & ~b, axis=1).astype(float), np.cumsum(b & ~a, axis=1).astype(float)
    bar = math.log(THRESHOLD_FACTOR / alpha)
    log_a, log_b = _log_evidences(wins, losses, lambdas)
    crossed = (log_a >= bar) | (log_b >= bar)
    first = np.where(crossed.any(axis=1), crossed.argmax(axis=1) + 1, 0)
    winners = []
    for i, t in enumerate(first):
        if t == 0:
            winners.append(None)
        else:
            winners.append("A" if log_a[i, t - 1] >= log_b[i, t - 1] else "B")
    return first, winners


def compare_policies(a_success, b_success, alpha: float = ALPHA) -> dict:
    a_success, b_success = list(a_success), list(b_success)
    if len(a_success) != len(b_success):
        raise ValueError("the two result lists must have the same length")
    t = SequentialTest(alpha)
    for x, y in zip(a_success, b_success, strict=True):
        t.update(x, y)
        if t.decision:
            break
    return {"decision": t.decision, "pairs_used": t.decided_at or len(a_success), "pairs_total": len(a_success),
            "discordant": t.discordant, "a_only": t.a_wins, "b_only": t.b_wins, "alpha": alpha}


# --- the check: error rates on simulated comparisons ---------------------------------------------------------------------------

EQUAL_CASES = (0.5, 0.9, 0.99)                      # both policies lift with this probability; 0.99 cannot fail (module docstring)
BETTER_CASES = ((0.9, 0.7), (0.95, 0.5), (0.6, 0.5))   # A truly better than B; the last is near the boundary, so the wrong-winner rate can be non-zero
PAIRS = 100


def _simulate(pa: float, pb: float, trials: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    times, winners = decision_times(rng.random((trials, PAIRS)) < pa, rng.random((trials, PAIRS)) < pb)
    decided = [i for i, w in enumerate(winners) if w is not None]
    return {"a": pa, "b": pb, "declared_a": sum(w == "A" for w in winners) / trials, "declared_b": sum(w == "B" for w in winners) / trials,
            "decided": len(decided) / trials, "mean_pairs_when_decided": float(np.mean(times[decided])) if decided else None}


def check(trials: int, runs_dir: Path) -> tuple[Path, list[str], dict]:
    equal = [_simulate(p, p, trials, 100 + i) for i, p in enumerate(EQUAL_CASES)]
    better = [_simulate(pa, pb, trials, 200 + i) for i, (pa, pb) in enumerate(BETTER_CASES)]
    problems = []
    for row in equal:
        if row["decided"] > ALPHA:
            problems.append(f"equal policies at {row['a']}: a winner was declared in {row['decided']:.3f} of {trials} comparisons (bound {ALPHA})")
    for row in better:
        if row["declared_b"] > ALPHA:
            problems.append(f"A at {row['a']} against B at {row['b']}: the wrong winner was declared in {row['declared_b']:.3f} of {trials} (bound {ALPHA})")
    folder = new_run_folder(runs_dir, "sequential-check")
    result = {"alpha": ALPHA, "threshold_factor": THRESHOLD_FACTOR, "lambdas": list(LAMBDAS), "trials": trials, "pairs": PAIRS,
              "equal": equal, "better": better, "problems": problems}
    (folder / "results.json").write_text(json.dumps(result, indent=1))
    return folder, problems, result


# --- comparing two policies of a recorded run ----------------------------------------------------------------------------------

def _success_by_seed(data, name: str) -> tuple[list[int], list[bool]]:
    rows = data["policies"].get(name) if isinstance(data.get("policies"), dict) else None
    if not isinstance(rows, list) or not rows:
        raise SequentialError(f"results.json has no non-empty list of episodes for policy {name!r}")
    seeds, flags = [], []
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or isinstance(r.get("seed"), bool) or not isinstance(r.get("seed"), int) or not isinstance(r.get("success"), bool):
            raise SequentialError(f"policy {name!r} episode {i} needs an integer seed and a true/false success")
        seeds.append(r["seed"])
        flags.append(r["success"])
    if len(set(seeds)) != len(seeds):
        raise SequentialError(f"policy {name!r} lists a seed twice: the comparison is on the same seeds, once each")
    return seeds, flags


def compare_run(folder: Path, a: str, b: str, alpha: float = ALPHA) -> dict:
    try:
        data = json.loads((Path(folder) / "results.json").read_text())
    except (OSError, ValueError, RecursionError) as e:
        raise SequentialError(f"cannot read {folder}/results.json: {e!r}") from e
    if not isinstance(data, dict):
        raise SequentialError("results.json is not an object")
    if a == b:
        raise SequentialError(f"{a!r} compared with itself: give two different policies")
    seeds_a, flags_a = _success_by_seed(data, a)
    seeds_b, flags_b = _success_by_seed(data, b)
    if seeds_a != seeds_b:
        raise SequentialError(f"{a!r} and {b!r} were not scored on the same seeds in the same order")
    if data.get("seeds") != seeds_a:
        raise SequentialError("the file's own list of seeds does not equal the seeds of the episodes (a missing, edited or mixed-up file)")
    return compare_policies(flags_a, flags_b, alpha)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m rll.sequential")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("--trials", type=int, default=10_000)
    c.add_argument("--runs", type=Path, default=Path("runs"))
    p = sub.add_parser("compare")
    p.add_argument("folder", type=Path)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--alpha", type=float, default=ALPHA)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if args.cmd == "compare":
        try:
            out = compare_run(args.folder, args.a, args.b, args.alpha)
        except (SequentialError, ValueError) as e:
            print(f"FAIL: {e}")
            return 1
        names = {"A": args.a, "B": args.b}
        if out["decision"]:
            loser = args.b if out["decision"] == "A" else args.a
            print(f"{names[out['decision']]} is better than {loser}: decided after {out['pairs_used']} of {out['pairs_total']} pairs "
                  f"({out['a_only']} seeds only {args.a} lifted, {out['b_only']} only {args.b}); a wrong decision has probability at most {args.alpha}")
        else:
            print(f"undecided after {out['pairs_total']} pairs: {out['a_only']} seeds only {args.a} lifted, {out['b_only']} only {args.b}; "
                  "the evidence does not separate them")
        return 0
    if args.trials < 1:
        print(f"FAIL: --trials must be at least 1, got {args.trials}")
        return 1
    try:
        folder, problems, result = check(args.trials, args.runs)
    except OSError as e:
        print(f"FAIL: cannot write the run folder: {e}")
        return 1
    for row in result["equal"]:
        print(f"equal policies at {row['a']}: declared different in {row['decided']:.4f} of {args.trials} comparisons (bound {ALPHA})")
    for row in result["better"]:
        mean = "-" if row["mean_pairs_when_decided"] is None else f"{row['mean_pairs_when_decided']:.1f}"
        print(f"A {row['a']} vs B {row['b']}: wrong winner in {row['declared_b']:.4f} (bound {ALPHA}); right winner in {row['declared_a']:.3f}, "
              f"mean pairs when decided {mean} of {PAIRS}")
    print(f"results: {folder}")
    if problems:
        print("FAIL: " + "; ".join(problems))
        return 1
    print("PASS: every error rate is at or below alpha")
    return 0


if __name__ == "__main__":
    sys.exit(main())
