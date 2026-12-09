"""
Part E experiment: run the labelled tolerant-retrieval queries on the sample
dataset and print Markdown tables for the report.

    python experiments/run_tolerant_experiment.py [--k 3] [--jaccard 0.3]
                                                  [--max-edit 2] [--transpositions]

Uses the default sidebar settings (lowercase, split hyphens, remove stop
words). Timings depend on the machine; report the numbers from your own run.
"""
import argparse
import os
import platform
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import ir_core as ir                                                    # noqa: E402
from parts.tolerant_retrieval import (EVAL_QUERIES, TolerantIndex,      # noqa: E402
                                      evaluate, parameter_sweep, summarise)


def md_table(rows, cols):
    def fmt(v):
        if v is None:
            return "-"
        if isinstance(v, bool):
            return "yes" if v else "no"
        if isinstance(v, float):
            return f"{v:.3f}"
        return str(v).replace("|", "\\|")
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    out += ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--jaccard", type=float, default=0.3)
    ap.add_argument("--max-edit", type=int, default=2)
    ap.add_argument("--transpositions", action="store_true")
    ap.add_argument("--repeats", type=int, default=5)
    a = ap.parse_args()

    docs, _ = ir.load_folder(os.path.join(ROOT, "dataset"))
    opts = ir.PreprocOptions(normalize="none")
    df = {}
    for d in docs:
        for t in set(ir.preprocess(d["text"], opts)):
            df[t] = df.get(t, 0) + 1
    ti = TolerantIndex(df, a.k)

    print(f"# Part E results\n\n{len(docs)} documents, {len(df)} surface terms, "
          f"{len(ti.kgram)} distinct {a.k}-grams, index build {ti.build_ms:.1f} ms. "
          f"k={a.k}, Jaccard >= {a.jaccard}, max edit distance {a.max_edit}, "
          f"transposition = {'1' if a.transpositions else '2'} edit(s), "
          f"median of {a.repeats} runs. Python {platform.python_version()}, "
          f"{platform.system()} {platform.machine()}.\n")

    rows, skipped = evaluate(ti, EVAL_QUERIES, jaccard_min=a.jaccard, max_edit=a.max_edit,
                             transpositions=a.transpositions, repeats=a.repeats)
    if skipped:
        print("Skipped (expected word not in vocabulary):", [q.query for q in skipped], "\n")

    print("## Summary\n")
    print(md_table(summarise(rows), ["Task", "Method", "Queries", "Top-1 accuracy",
                                     "Found in top 5 / matches", "Median ms", "Avg candidates"]))

    print("\n## Spelling and name queries\n")
    corr = [r for r in rows if r["Kind"] != "wildcard"]
    print(md_table(corr, ["Query", "Expected", "Error", "Method", "Output", "Top1", "Top5",
                          "Candidates", "ms"]))

    print("\n## Wildcard queries\n")
    wild = [r for r in rows if r["Kind"] == "wildcard"]
    print(md_table(wild, ["Query", "Expected", "Error", "Candidates", "FalsePositives",
                          "Matches", "Top5", "AllCorrect", "ms"]))

    print("\n## Parameter sweep (spelling and name queries, k-gram + edit distance)\n")
    print(md_table(parameter_sweep(df, EVAL_QUERIES, max_edit=a.max_edit),
                   ["k", "Jaccard threshold", "Queries", "Top-1 accuracy",
                    "Avg edit-distance computations", "Total ms", "k-grams in index"]))


if __name__ == "__main__":
    main()
