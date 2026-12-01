"""
evaluate_ner.py

Entity-level evaluation for NER, following the schemes covered in the
CS6120 NER lecture (SemEval-2013 / MUC definitions, as implemented in
David Batista's NER-Evaluation code).

Each predicted entity is compared with the gold entities in the same
sentence and falls into one of the lecture's scenarios:
    I.   Exact match: same boundaries and same type.
    II.  Spurious: the system hypothesised an entity that is not there.
    III. Missing: the system missed a gold entity.
    IV.  Wrong type: same boundaries, different type.
    V.   Wrong boundaries: overlapping span, same type.
    VI.  Wrong boundaries and type: overlapping span, different type.

These are scored under four schemes:
    - strict:  boundaries AND type must match (main metric, matches
               published SciERC results and CoNLL scoring)
    - exact:   boundaries must match, type ignored
    - partial: overlapping boundaries earn half credit, type ignored
    - type:    any overlap with the correct type counts

For each scheme, with MUC counts COR, INC, PAR, MIS, SPU:
    POS (gold)      = COR + INC + PAR + MIS
    ACT (predicted) = COR + INC + PAR + SPU
    strict, exact:  P = COR / ACT,              R = COR / POS
    partial, type:  P = (COR + 0.5 PAR) / ACT,  R = (COR + 0.5 PAR) / POS

Per-type strict precision, recall and F1 are also reported, plus their
macro average, so rare classes such as Metric are not hidden by the
frequent ones.

Spans everywhere are (start, end, label) with an INCLUSIVE end.
"""

from collections import Counter


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# The four SemEval evaluation schemes, in reporting order
SCHEMES = ("strict", "exact", "partial", "type")

# Readable names for the lecture's error scenarios
SCENARIOS = (
    "correct",            # I
    "spurious",           # II
    "missing",            # III
    "wrong_type",         # IV
    "wrong_boundary",     # V
    "wrong_boundary_and_type",  # VI
)

# MUC count each scenario produces under each scheme
SCENARIO_TO_MUC = {
    "correct":                 {"strict": "COR", "exact": "COR", "partial": "COR", "type": "COR"},
    "spurious":                {"strict": "SPU", "exact": "SPU", "partial": "SPU", "type": "SPU"},
    "missing":                 {"strict": "MIS", "exact": "MIS", "partial": "MIS", "type": "MIS"},
    "wrong_type":              {"strict": "INC", "exact": "COR", "partial": "COR", "type": "INC"},
    "wrong_boundary":          {"strict": "INC", "exact": "INC", "partial": "PAR", "type": "COR"},
    "wrong_boundary_and_type": {"strict": "INC", "exact": "INC", "partial": "PAR", "type": "INC"},
}


# ---------------------------------------------------------------------------
# Matching one sentence
# ---------------------------------------------------------------------------

def overlaps(a, b):
    """
    Check whether two spans share at least one token.

    Args:
        a (tuple): Span (start, end, label), end inclusive.
        b (tuple): Span (start, end, label), end inclusive.

    Returns:
        bool: True if the spans overlap.
    """
    return a[0] <= b[1] and b[0] <= a[1]


def classify_sentence(gold, pred):
    """
    Assign every predicted and gold entity in a sentence to a scenario.

    Each predicted entity is matched to at most one gold entity, trying
    the closest kind of match first: exact match, then same boundaries,
    then any overlap. Gold entities never matched are 'missing'.

    Args:
        gold (list[tuple]): Gold spans for the sentence.
        pred (list[tuple]): Predicted spans for the sentence.

    Returns:
        list[tuple]: (scenario, gold_span or None, pred_span or None)
        for every outcome in the sentence.
    """
    outcomes = []
    unmatched_gold = list(gold)  # gold spans not yet paired with a prediction

    for p in pred:
        # I. Exact boundaries and type
        if p in unmatched_gold:
            unmatched_gold.remove(p)
            outcomes.append(("correct", p, p))
            continue

        # IV. Exact boundaries, different type
        same_bounds = [g for g in unmatched_gold if g[:2] == p[:2]]
        if same_bounds:
            g = same_bounds[0]
            unmatched_gold.remove(g)
            outcomes.append(("wrong_type", g, p))
            continue

        # V / VI. Overlapping boundaries; prefer a gold span of the same type
        overlapping = [g for g in unmatched_gold if overlaps(g, p)]
        if overlapping:
            same_type = [g for g in overlapping if g[2] == p[2]]
            g = (same_type or overlapping)[0]
            unmatched_gold.remove(g)
            scenario = "wrong_boundary" if g[2] == p[2] else "wrong_boundary_and_type"
            outcomes.append((scenario, g, p))
            continue

        # II. No gold entity anywhere near this prediction
        outcomes.append(("spurious", None, p))

    # III. Gold entities that no prediction reached
    outcomes.extend(("missing", g, None) for g in unmatched_gold)
    return outcomes


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

def _prf(correct, n_pred, n_gold):
    """
    Compute precision, recall and F1, returning 0 instead of dividing by zero.

    Args:
        correct (float): Credited matches.
        n_pred (int): Number of predicted entities (ACT).
        n_gold (int): Number of gold entities (POS).

    Returns:
        dict: precision, recall and f1.
    """
    p = correct / n_pred if n_pred else 0.0
    r = correct / n_gold if n_gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f}


def scheme_scores(scenario_counts):
    """
    Turn scenario counts into MUC counts and P/R/F1 for each scheme.

    Args:
        scenario_counts (Counter): Number of outcomes per scenario.

    Returns:
        dict: For each scheme, its MUC counts plus precision, recall and f1.
    """
    results = {}
    for scheme in SCHEMES:
        muc = Counter()
        for scenario, n in scenario_counts.items():
            muc[SCENARIO_TO_MUC[scenario][scheme]] += n

        pos = muc["COR"] + muc["INC"] + muc["PAR"] + muc["MIS"]  # gold total
        act = muc["COR"] + muc["INC"] + muc["PAR"] + muc["SPU"]  # predicted total

        # Partial-credit schemes give half a point for each partial match
        credit = muc["COR"] + (0.5 * muc["PAR"] if scheme in ("partial", "type") else 0)

        results[scheme] = {**{k: muc[k] for k in ("COR", "INC", "PAR", "MIS", "SPU")},
                           **_prf(credit, act, pos)}
    return results


def evaluate(gold_sentences, pred_sentences, entity_types):
    """
    Evaluate predictions against gold entities over a whole split.

    Args:
        gold_sentences (list[list[tuple]]): Gold spans, one list per sentence.
        pred_sentences (list[list[tuple]]): Predicted spans, same order.
        entity_types (iterable[str]): Entity types to report per type.

    Returns:
        dict: 'schemes' (overall SemEval/MUC scores), 'per_type' (strict
        P/R/F1 and support per type), 'macro_f1' (strict, averaged over
        types) and 'scenarios' (counts of each lecture error scenario,
        overall and per type).
    """
    if len(gold_sentences) != len(pred_sentences):
        raise ValueError("Gold and predicted lists must have one entry per sentence.")

    scenario_counts = Counter()
    # Per-type scenario counts, keyed by the gold type (or predicted type for spurious)
    scenarios_by_type = {t: Counter() for t in entity_types}
    # Per-type strict counts: exact matches, predictions and gold entities
    tp, n_pred, n_gold = Counter(), Counter(), Counter()

    for gold, pred in zip(gold_sentences, pred_sentences):
        for scenario, g, p in classify_sentence(gold, pred):
            scenario_counts[scenario] += 1
            owner = (g or p)[2]
            if owner in scenarios_by_type:
                scenarios_by_type[owner][scenario] += 1

        # Strict per-type counts: an entity is correct only on an exact match
        gold_set, pred_set = set(gold), set(pred)
        for span in pred_set:
            n_pred[span[2]] += 1
            tp[span[2]] += span in gold_set
        for span in gold_set:
            n_gold[span[2]] += 1

    per_type = {t: {**_prf(tp[t], n_pred[t], n_gold[t]), "support": n_gold[t]}
                for t in entity_types}

    return {
        "schemes": scheme_scores(scenario_counts),
        "per_type": per_type,
        "macro_f1": sum(v["f1"] for v in per_type.values()) / len(per_type),
        "scenarios": {
            "overall": {s: scenario_counts[s] for s in SCENARIOS},
            "by_type": {t: {s: c[s] for s in SCENARIOS} for t, c in scenarios_by_type.items()},
        },
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def format_report(results):
    """
    Build a readable text report of the evaluation results.

    Args:
        results (dict): Output of evaluate().

    Returns:
        str: Multi-line report with scheme scores, per-type scores and
        the error-scenario breakdown.
    """
    lines = ["Scheme     Precision  Recall     F1     COR   INC   PAR   MIS   SPU"]
    for scheme, s in results["schemes"].items():
        lines.append(f"{scheme:<10} {s['precision']:>8.3f} {s['recall']:>7.3f} {s['f1']:>7.3f}  "
                     f"{s['COR']:>5} {s['INC']:>5} {s['PAR']:>5} {s['MIS']:>5} {s['SPU']:>5}")

    lines.append("\nStrict, per type      Precision  Recall     F1   Support")
    for t, s in results["per_type"].items():
        lines.append(f"{t:<22} {s['precision']:>8.3f} {s['recall']:>7.3f} {s['f1']:>7.3f} {s['support']:>8}")
    lines.append(f"{'Macro average':<22} {'':>8} {'':>7} {results['macro_f1']:>7.3f}")

    lines.append("\nError scenarios (lecture I-VI)")
    for scenario, n in results["scenarios"]["overall"].items():
        lines.append(f"  {scenario:<26}{n:>6}")
    return "\n".join(lines)