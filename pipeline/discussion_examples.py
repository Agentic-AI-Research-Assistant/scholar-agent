"""
discussion_examples.py

Picks example claims for the report's Discussion from a finished system
evaluation (saved files only: no models, no API calls). Three kinds:

  A  no evidence in the corpus: Scholar-Agent says unclear, the LLM alone commits to a verdict
  B  evidence exists: Scholar-Agent cites a gold paper, the LLM alone names none
  C  a failure: the LLM alone is right and Scholar-Agent is wrong

Usage (from the repo root):
    python -m pipeline.discussion_examples              # 3 candidates of each kind
    python -m pipeline.discussion_examples --per-kind 5
"""

import argparse
import json
import textwrap

from pipeline.evaluate_system import (GOLD_STANCE, OUT_ROOT, draw, gold_found, load_claims,
                                      load_titles, read_cache)


def wrap(text, indent="      "):
    return textwrap.fill(" ".join(str(text).split()), 100, initial_indent=indent, subsequent_indent=indent)


def show(kind, c, sys_rec, llm_rec, sys_j, llm_j, titles):
    gold = set(c["evidence_docs"])
    print(f"\n[{kind}] claim {c['id']}  gold label: {c['label']}")
    print(wrap(c["claim"], "  CLAIM: "))
    if gold:
        print("  Gold evidence papers:")
        for d in sorted(gold):
            print(wrap(f"[{d}] {titles.get(d, '?')}"))
    r = sys_rec["result"]
    print(f"  SCHOLAR-AGENT (judged: {sys_j['stance']}):")
    print(wrap(r["answer"] or "(no answer)"))
    cited = sorted({d for cl in r["claims"] for d in cl["doc_ids"]})
    for d in cited:
        mark = "  <- gold evidence" if d in gold else ""
        print(wrap(f"cites [{d}] {titles.get(d, '?')}{mark}"))
    if r.get("removed_claims"):
        print(f"      ({len(r['removed_claims'])} unsupported claim(s) removed by verification)")
    l = llm_rec["result"]
    print(f"  LLM ALONE (judged: {llm_j['stance']}):")
    print(wrap(l["answer"] or "(no answer)"))
    for paper in l.get("papers", []):
        print(wrap(f"names: {paper.get('title')} ({paper.get('first_author', '?')}, {paper.get('year', '?')})"))


def main():
    parser = argparse.ArgumentParser(description="Example claims for the Discussion.")
    parser.add_argument("--run", default="n100_seed0")
    parser.add_argument("--per-kind", type=int, default=3)
    args = parser.parse_args()

    run_dir = OUT_ROOT / args.run
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    claims = draw(load_claims(), summary["n"], summary["seed"])
    titles = load_titles()
    sys_a, sys_j = read_cache(run_dir / "answers_full.jsonl"), read_cache(run_dir / "judgments_full.jsonl")
    llm_a, llm_j = read_cache(run_dir / "answers_llm_only.jsonl"), read_cache(run_dir / "judgments_llm_only.jsonl")

    kinds = {"A": [], "B": [], "C": []}
    for c in claims:
        i = c["id"]
        if not all(i in d for d in (sys_a, sys_j, llm_a, llm_j)):
            continue
        want = GOLD_STANCE[c["label"]]
        sys_ok, llm_ok = sys_j[i]["stance"] == want, llm_j[i]["stance"] == want
        if c["label"] == "NOT_ENOUGH_INFO" and sys_ok and not llm_ok:
            kinds["A"].append(c)
        elif c["evidence_docs"] and gold_found(c, sys_a[i]["result"], titles) \
                and not gold_found(c, llm_a[i]["result"], titles):
            kinds["B"].append(c)
        if llm_ok and not sys_ok:
            kinds["C"].append(c)

    names = {"A": "No evidence: Scholar-Agent says unclear, the LLM commits",
             "B": "Scholar-Agent cites the gold paper, the LLM names none",
             "C": "Failure: the LLM is right, Scholar-Agent is wrong"}
    for k, found in kinds.items():
        print("\n" + "=" * 100 + f"\n{k}. {names[k]}  ({len(found)} claims of this kind)\n" + "=" * 100)
        for c in found[:args.per_kind]:
            i = c["id"]
            show(k, c, sys_a[i], llm_a[i], sys_j[i], llm_j[i], titles)


if __name__ == "__main__":
    main()