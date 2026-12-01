"""
Part B — Compare stemming and lemmatization on the BBC sample collection.

Relevance labels are derived from the BBC category in each sample filename.
The same 15 queries are evaluated under both normalisation methods.
"""

import re
import statistics
import pandas as pd
import streamlit as st

TITLE = "Part B - Stemming vs Lemmatization"

QUERIES = {
    "business": [
        "company profits and shares",
        "oil prices rising",
        "economic growth forecasts",
    ],
    "entertainment": [
        "film awards ceremony",
        "singer released new album",
        "box office movies",
    ],
    "politics": [
        "general election campaign",
        "labour party leader",
        "government plans for taxes",
    ],
    "sport": [
        "football matches won",
        "england rugby players",
        "tennis champion injured",
    ],
    "tech": [
        "mobile phones technology",
        "computer software users",
        "online games and internet",
    ],
}


def _category(name):
    value = str(name).lower()
    for category in QUERIES:
        if re.search(rf"(^|[^a-z]){category}([^a-z]|$)", value):
            return category
    return None


def _average_precision(ranked_doc_ids, relevant_category, categories):
    relevant_total = sum(1 for c in categories if c == relevant_category)
    if not relevant_total:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids, start=1):
        if categories[doc_id] == relevant_category:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / relevant_total


def evaluate(ctx):
    """Run a controlled retrieval-quality comparison using the shared corpus."""
    categories = [_category(doc["name"]) for doc in ctx.docs]
    if any(category is None for category in categories):
        missing = sum(category is None for category in categories)
        return None, (
            f"Cannot calculate category-based relevance for {missing} document(s). "
            "This experiment uses the BBC sample filenames as relevance labels. "
            "Load the supplied 60-article BBC sample dataset to run it."
        )

    # Hold all preprocessing choices constant except the normalisation method.
    base = ctx.opts
    configs = {
        "No normalisation": ctx.ir.PreprocOptions(
            base.lowercase, base.hyphen, base.stopwords, "none"
        ),
        "Stemming (Porter)": ctx.ir.PreprocOptions(
            base.lowercase, base.hyphen, base.stopwords, "stem"
        ),
        "Lemmatization (WordNet)": ctx.ir.PreprocOptions(
            base.lowercase, base.hyphen, base.stopwords, "lemma"
        ),
    }

    summary_rows = []
    detail_rows = []
    for label, opts in configs.items():
        doc_tokens = {
            doc_id: ctx.ir.preprocess(doc["text"], opts)
            for doc_id, doc in enumerate(ctx.docs)
        }
        index = ctx.ir.InvertedIndex(doc_tokens)
        p5_values, p10_values, ap_values = [], [], []

        for category, queries in QUERIES.items():
            for query in queries:
                query_tokens = ctx.ir.preprocess(query, opts)
                ranked = [
                    doc_id for doc_id, _ in
                    ctx.ir.search_tfidf(index, query_tokens, top_k=len(ctx.docs))
                ]
                p5 = sum(categories[d] == category for d in ranked[:5]) / 5
                p10 = sum(categories[d] == category for d in ranked[:10]) / 10
                ap = _average_precision(ranked, category, categories)
                p5_values.append(p5)
                p10_values.append(p10)
                ap_values.append(ap)
                detail_rows.append({
                    "Preprocessing": label,
                    "Category": category.title(),
                    "Query": query,
                    "Processed query": " ".join(query_tokens),
                    "P@5": round(p5, 3),
                    "P@10": round(p10, 3),
                    "Average precision": round(ap, 3),
                })

        summary_rows.append({
            "Method": label,
            "Vocabulary size": index.vocab_size,
            "Total indexed tokens": sum(index.doc_len.values()),
            "Mean P@5": statistics.mean(p5_values),
            "Mean P@10": statistics.mean(p10_values),
            "MAP": statistics.mean(ap_values),
        })

    summary = pd.DataFrame(summary_rows)
    for col in ["Mean P@5", "Mean P@10", "MAP"]:
        summary[col] = summary[col].round(3)
    details = pd.DataFrame(detail_rows)
    return (summary, details), None


def render(ctx):
    st.subheader("Stemming vs Lemmatization")
    st.write(
        "This experiment runs the same 15 queries against the same BBC collection. "
        "Only the normalisation method changes; lowercasing, hyphen handling and "
        "stop-word settings are held at the current sidebar values."
    )
    st.info(
        "**Relevance assumption:** a document is relevant to a query when its BBC "
        "category matches the query category. This is a simple, reproducible "
        "category-based relevance judgement, not human relevance annotation."
    )

    if not st.button("Run preprocessing comparison", type="primary", key="b_run"):
        st.caption("Click the button to calculate the results.")
        return

    with st.spinner("Evaluating 15 queries under three preprocessing methods..."):
        result, error = evaluate(ctx)

    if error:
        st.warning(error)
        return

    summary, details = result
    st.markdown("#### Overall results")
    st.dataframe(summary, hide_index=True, use_container_width=True)
    st.bar_chart(summary.set_index("Method")[["Mean P@5", "Mean P@10", "MAP"]])

    best = summary.sort_values("MAP", ascending=False).iloc[0]
    st.markdown("#### Inference")
    st.write(
        f"Under the current corpus and category-based relevance labels, "
        f"**{best['Method']}** achieved the highest MAP "
        f"({best['MAP']:.3f}). MAP measures the ranking quality across all "
        f"15 queries; P@5 and P@10 show the proportion of relevant documents "
        f"among the first 5 and 10 results."
    )
    st.caption(
        "Do not conclude that one method is universally better. The conclusion "
        "applies to this BBC collection, these queries and this relevance definition."
    )

    st.markdown("#### Per-query results")
    method = st.selectbox(
        "Choose a preprocessing method",
        summary["Method"].tolist(),
        key="b_detail_method",
    )
    st.dataframe(
        details[details["Preprocessing"] == method].drop(columns=["Preprocessing"]),
        hide_index=True,
        use_container_width=True,
    )
