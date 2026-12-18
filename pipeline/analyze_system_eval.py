"""
analyze_system_eval.py

Significance tests and a per-label breakdown for a finished system
evaluation, from its saved files alone (no models, no API calls).

Every configuration answered the same claims, so comparisons are paired:
    - answer accuracy and evidence recall (right or wrong per claim):
      McNemar's exact test, from the claims where the two configurations disagree
    - citation precision and faithfulness (ratios over citations and claims):
      a paired bootstrap over claims, giving a 95% confidence interval
      for the difference

Each configuration is compared with a baseline, the full system by default (--baseline). A difference counts as
significant at p < 0.05, or when its 95% interval excludes zero.

Usage (from the repo root, after evaluate_system.py):
    python -m pipeline.analyze_system_eval                 # run n100_seed0
    python -m pipeline.analyze_system_eval --run n100_seed0
    python -m pipeline.analyze_system_eval --baseline no_verify   # everything against no_verify
"""

import argparse
import json
import math
import random
from collections import Counter

from pipeline.evaluate_system import (CONFIGS, GOLD_STANCE, OUT_ROOT, draw, gold_found, load_claims,
                                      load_titles, read_cache)


# ---------------------------------------------------------------------------
# Per-claim outcomes
# ---------------------------------------------------------------------------

def per_claim(claims, answers, judgments, titles=None):
    """
    The outcome of every claim for one configuration.

    Returns:
        dict: claim_id -> {label, recall (bool or None), cite_good, cite_n,
        correct (bool or None), faithful, final}.
    """
    out = {}
    for c in claims:
        rec = answers.get(c["id"])
        if rec is None:
            continue
        result = rec["result"]
        retrieved = {s["doc_id"] for s in result["sources"]}
        o = {"label": c["label"], "recall": None, "cite_good": 0, "cite_n": 0,
             "correct": None, "faithful": 0, "final": 0,
             "gold_found": gold_found(c, result, titles or {})}
        if c["cited_docs"] and result.get("retrieval", True):
            o["recall"] = bool(retrieved & set(c["cited_docs"]))
        if c["evidence_docs"]:
            for claim in result["claims"]:
                for d in claim["doc_ids"]:
                    o["cite_n"] += 1
                    o["cite_good"] += d in c["evidence_docs"]
        j = judgments.get(c["id"])
        if j is not None:
            o["correct"] = j["stance"] == GOLD_STANCE[c["label"]]
            verdict = {(text, d): v for text, d, v in j["pairs"]}
            for claim in result["claims"]:
                o["final"] += 1
                o["faithful"] += any(verdict.get((claim["text"], d)) == "supported"
                                     for d in claim["doc_ids"])
        out[c["id"]] = o
    return out


# ---------------------------------------------------------------------------
# Tests (pure Python)
# ---------------------------------------------------------------------------

def mcnemar_exact(a, b):
    """
    Two-sided exact McNemar test for paired right/wrong outcomes.

    Args:
        a, b (list[bool]): Outcomes of two systems on the same items.

    Returns:
        tuple: (only_a, only_b, p) where only_a counts items only a got right.
    """
    only_a = sum(x and not y for x, y in zip(a, b))
    only_b = sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n
    return only_a, only_b, min(1.0, 2 * tail)


def ratio(outcomes, num, den):
    total = sum(o[den] for o in outcomes)
    return sum(o[num] for o in outcomes) / total if total else float("nan")


def bootstrap_diff(first, second, num, den, rounds=10000, seed=0):
    """
    Paired bootstrap 95% interval for ratio(first) - ratio(second).

    Args:
        first, second (dict): claim_id -> outcome, for two configurations.
        num, den (str): Outcome keys of the ratio's numerator and denominator.

    Returns:
        tuple: (difference, low, high)
    """
    ids = sorted(set(first) & set(second))
    diff = ratio([first[i] for i in ids], num, den) - ratio([second[i] for i in ids], num, den)
    rng = random.Random(seed)
    samples = []
    for _ in range(rounds):
        pick = [rng.choice(ids) for _ in ids]
        a = ratio([first[i] for i in pick], num, den)
        b = ratio([second[i] for i in pick], num, den)
        if not (math.isnan(a) or math.isnan(b)):
            samples.append(a - b)
    if not samples:  # the measure does not exist for one of the two (e.g. no citations)
        return float("nan"), float("nan"), float("nan")
    samples.sort()
    return diff, samples[int(0.025 * len(samples))], samples[int(0.975 * len(samples)) - 1]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def analyze(outcomes, baseline="full"):
    """Per-label accuracy, and each configuration against the baseline."""
    names = list(outcomes)
    lines = ["Answer accuracy by gold label (claims judged in brackets)",
             f"{'':<20}" + "".join(f"{n:>14}" for n in names)]
    labels = sorted({o["label"] for o in outcomes[baseline].values()})
    for lab in labels:
        cells = ""
        for n in names:
            judged = [o for o in outcomes[n].values() if o["label"] == lab and o["correct"] is not None]
            acc = sum(o["correct"] for o in judged) / len(judged) if judged else float("nan")
            cells += f"{acc:.3f} ({len(judged)})".rjust(14)
        lines.append(f"{lab:<20}{cells}")

    lines += ["", f"Each configuration against '{baseline}' (paired over the same claims)", ""]
    base = outcomes[baseline]
    for n in names:
        if n == baseline:
            continue
        other = outcomes[n]
        ids = sorted(set(base) & set(other))
        lines.append(f"{baseline} vs {n}:")
        for measure in ("correct", "recall", "gold_found"):
            pairs = [(base[i][measure], other[i][measure]) for i in ids
                     if base[i][measure] is not None and other[i][measure] is not None]
            if not pairs:
                continue
            a, b = [x for x, _ in pairs], [y for _, y in pairs]
            only_a, only_b, p = mcnemar_exact(a, b)
            diff = (sum(a) - sum(b)) / len(pairs) if pairs else 0
            name = {"correct": "answer accuracy", "recall": "evidence recall",
                    "gold_found": "gold paper found"}[measure]
            mark = "significant" if p < 0.05 else "not significant"
            lines.append(f"  {name:<20} difference {diff:+.3f}   only {baseline} right {only_a:>3}, "
                         f"only {n} right {only_b:>3}   McNemar p = {p:.3f} ({mark})")
        for name, num, den in (("citation precision", "cite_good", "cite_n"),
                               ("faithfulness", "faithful", "final")):
            diff, low, high = bootstrap_diff(base, other, num, den)
            if math.isnan(diff):
                continue
            mark = "significant" if low > 0 or high < 0 else "not significant"
            lines.append(f"  {name:<20} difference {diff:+.3f}   95% interval [{low:+.3f}, {high:+.3f}] ({mark})")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Significance tests for a finished system evaluation.")
    parser.add_argument("--run", default="n100_seed0", help="Folder in experiments/system_eval/")
    parser.add_argument("--baseline", default="full", choices=list(CONFIGS),
                        help="Configuration every other one is compared with (default: full)")
    args = parser.parse_args()

    run_dir = OUT_ROOT / args.run
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    claims = draw(load_claims(), summary["n"], summary["seed"])
    print(f"{len(claims)} claims: {dict(Counter(c['label'] for c in claims))}\n")

    titles = load_titles()
    outcomes = {}
    for name in CONFIGS:
        answers = read_cache(run_dir / f"answers_{name}.jsonl")
        judgments = read_cache(run_dir / f"judgments_{name}.jsonl")
        if answers:
            outcomes[name] = per_claim(claims, answers, judgments, titles)

    if args.baseline not in outcomes:
        raise SystemExit(f"No results for '{args.baseline}' in {run_dir}")
    report = analyze(outcomes, baseline=args.baseline)
    print(report)
    out = run_dir / ("significance.txt" if args.baseline == "full" else f"significance_vs_{args.baseline}.txt")
    out.write_text(report + "\n", encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()