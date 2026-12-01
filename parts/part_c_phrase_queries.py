"""
Part C — Phrase query processing with Biword and Positional indexes.
Both indexes use the already-preprocessed document tokens from Part A.
"""

from collections import defaultdict
import pandas as pd
import streamlit as st

TITLE = "Part C - Phrase Queries"


def build_biword_index(doc_tokens):
    """(word_i, word_i+1) -> set of document IDs containing that adjacent pair."""
    index = defaultdict(set)
    for doc_id, tokens in doc_tokens.items():
        for i in range(len(tokens) - 1):
            index[(tokens[i], tokens[i + 1])].add(doc_id)
    return dict(index)


def build_positional_index(doc_tokens):
    """term -> doc_id -> ordered list of zero-based token positions."""
    index = defaultdict(lambda: defaultdict(list))
    for doc_id, tokens in doc_tokens.items():
        for position, term in enumerate(tokens):
            index[term][doc_id].append(position)
    return {
        term: {doc_id: positions for doc_id, positions in postings.items()}
        for term, postings in index.items()
    }


def search_biword(index, phrase_terms):
    """Return candidates whose documents contain every adjacent query biword.

    For phrases longer than two words, this is a candidate test only: the
    matching pairs may occur at different positions, causing false positives.
    """
    if not phrase_terms:
        return set()
    if len(phrase_terms) == 1:
        return set()
    pairs = list(zip(phrase_terms, phrase_terms[1:]))
    pair_postings = [index.get(pair, set()) for pair in pairs]
    if any(not posting for posting in pair_postings):
        return set()
    return set.intersection(*(set(posting) for posting in pair_postings))


def search_positional(index, phrase_terms):
    """Return {doc_id: [start_positions]} for exact consecutive phrase matches."""
    if not phrase_terms:
        return {}
    if any(term not in index for term in phrase_terms):
        return {}

    candidate_docs = set(index[phrase_terms[0]])
    for term in phrase_terms[1:]:
        candidate_docs.intersection_update(index[term])

    matches = {}
    for doc_id in candidate_docs:
        starts = set(index[phrase_terms[0]][doc_id])
        for offset, term in enumerate(phrase_terms[1:], start=1):
            positions = set(index[term].get(doc_id, []))
            starts = {start for start in starts if start + offset in positions}
            if not starts:
                break
        if starts:
            matches[doc_id] = sorted(starts)
    return matches


def render(ctx):
    st.subheader("Biword Index vs Positional Index")
    st.write(
        "A phrase query asks for words in the exact order and next to one another. "
        "Both indexes below are built from the current preprocessed tokens shared "
        "by Part A."
    )

    biword = build_biword_index(ctx.tokens)
    positional = build_positional_index(ctx.tokens)

    st.markdown("#### 1. Index representations")
    left, right = st.columns(2)
    with left:
        st.markdown("**Biword index**")
        st.caption("Each adjacent two-word sequence points to documents containing it.")
        biword_rows = [
            {
                "Biword": f"{pair[0]} {pair[1]}",
                "Document frequency": len(doc_ids),
                "Document IDs (first 8)": ", ".join(map(str, sorted(doc_ids)[:8])),
            }
            for pair, doc_ids in sorted(biword.items())[:30]
        ]
        st.dataframe(pd.DataFrame(biword_rows), hide_index=True, use_container_width=True)
        st.caption(f"{len(biword):,} unique biwords in the index.")
    with right:
        st.markdown("**Positional index**")
        st.caption("Each term points to documents and the positions where it occurs.")
        pos_rows = []
        for term in sorted(positional)[:30]:
            sample = []
            for doc_id, positions in sorted(positional[term].items())[:4]:
                sample.append(f"{doc_id}: {positions[:8]}")
            pos_rows.append({
                "Term": term,
                "Document frequency": len(positional[term]),
                "Postings (doc_id: positions)": " | ".join(sample),
            })
        st.dataframe(pd.DataFrame(pos_rows), hide_index=True, use_container_width=True)
        st.caption(f"{len(positional):,} unique terms in the positional index.")

    st.markdown("#### 2. Search a phrase")
    phrase = st.text_input(
        "Enter a phrase",
        value="football matches",
        help="Try a phrase of 2 or more words. Query preprocessing follows the sidebar settings.",
        key="c_phrase",
    )
    if not phrase.strip():
        st.info("Enter a phrase to compare the two indexes.")
        return

    terms = ctx.preprocess(phrase)
    st.write("**Processed phrase:**", " → ".join(terms) if terms else "(no terms)")
    if not terms:
        st.warning("No query terms remain after preprocessing. Change the phrase or sidebar settings.")
        return
    if len(terms) < 2:
        st.warning(
            "A phrase query needs at least two terms. Enter two or more words; "
            "single-word lookup belongs in the regular inverted-index search."
        )
        return

    biword_docs = search_biword(biword, terms)
    positional_matches = search_positional(positional, terms)
    positional_docs = set(positional_matches)
    false_positives = biword_docs - positional_docs

    st.markdown("#### 3. Compare results")
    m1, m2, m3 = st.columns(3)
    m1.metric("Biword candidates", len(biword_docs))
    m2.metric("Exact positional matches", len(positional_docs))
    m3.metric("Biword false positives", len(false_positives))

    st.write(
        "**Biword result:** documents contain every adjacent pair from the query, "
        "but the pairs are not required to occur next to each other as one complete phrase."
    )
    st.write(
        "**Positional result:** each query term must occur at the exact consecutive "
        "position after the previous term. This verifies the full phrase."
    )
    st.caption(
        "Positions are zero-based token offsets in the preprocessed document. "
        "Both indexes use the same current sidebar preprocessing settings."
    )

    def rows_for(doc_ids, positions=None):
        rows = []
        for doc_id in sorted(doc_ids):
            row = {
                "Document ID": doc_id,
                "Document": ctx.names[doc_id],
            }
            if positions is not None:
                row["Phrase start positions (0-based)"] = positions[doc_id]
            rows.append(row)
        return rows

    lcol, rcol = st.columns(2)
    with lcol:
        st.markdown("**Biword candidates**")
        st.dataframe(
            pd.DataFrame(rows_for(biword_docs)),
            hide_index=True,
            use_container_width=True,
        )
    with rcol:
        st.markdown("**Exact positional matches**")
        st.dataframe(
            pd.DataFrame(rows_for(positional_docs, positional_matches)),
            hide_index=True,
            use_container_width=True,
        )

    if false_positives:
        st.warning(
            "False positives found: the biword index returned "
            f"{len(false_positives)} document(s) that do not contain the complete "
            "phrase consecutively. The positional index correctly rejects them."
        )
        st.dataframe(
            pd.DataFrame(rows_for(false_positives)),
            hide_index=True,
            use_container_width=True,
        )
    elif len(terms) >= 3:
        st.success(
            "No false positives occurred for this phrase in this collection. "
            "That does not remove the structural limitation of biword indexing."
        )
    else:
        st.caption(
            "For a two-word phrase, a biword is itself the complete phrase, so "
            "the two methods should return the same exact matches."
        )

    st.markdown("#### 4. Inference")
    st.write(
        f"For this query, the biword index returned {len(biword_docs)} candidate "
        f"document(s), while the positional index verified {len(positional_docs)} "
        f"exact match(es). Positional indexing is more precise for multiword phrases "
        f"because it checks token positions, not just the presence of component pairs."
    )
