"""
Part E - Tolerant retrieval (UI).

Shows how the system copes with imperfect queries: wildcard queries through a
k-gram index, spelling correction (k-gram candidates + Jaccard + Levenshtein),
and Soundex phonetic matching, plus a labelled evaluation.

The algorithms are in parts/tolerant_retrieval.py (plain Python).

Design choice: the tolerant indexes are built over *surface* words (lowercased,
same hyphen / stop-word settings as the sidebar, but NOT stemmed or
lemmatized). Wildcards and corrections must be real words: with stemming on,
'retrieval' is stored as 'retriev', so 'ret*val' could never match it. Every
surface word found is then run through the sidebar pipeline and looked up in
the shared inverted index, so the documents agree with the Search tab.
"""
import pandas as pd
import streamlit as st

from parts.tolerant_retrieval import (EVAL_QUERIES, TolerantIndex, evaluate,
                                      levenshtein, parameter_sweep, soundex_steps,
                                      summarise)

TITLE = "Part E - Tolerant Retrieval"


# --------------------------------------------------------------------------
# Building the vocabulary and indexes
# --------------------------------------------------------------------------

def surface_options(ctx):
    """Sidebar settings minus stemming/lemmatization, always lowercased."""
    return ctx.ir.PreprocOptions(lowercase=True, hyphen=ctx.opts.hyphen,
                                 stopwords=ctx.opts.stopwords, normalize="none")


def surface_df(ctx):
    """{surface word: number of documents containing it}."""
    df = {}
    for toks in ctx.tokens_with(surface_options(ctx)).values():
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    return df


@st.cache_resource(max_entries=8, show_spinner="Building k-gram and Soundex indexes...")
def build_index(signature, k, _ctx):
    """`signature` identifies the collection and settings; `_ctx` is not hashed."""
    return TolerantIndex(surface_df(_ctx), k)


def get_index(ctx, k):
    sig = (tuple(ctx.names), ctx.opts.hyphen, ctx.opts.stopwords)
    return build_index(sig, k, ctx)


def docs_for_term(ctx, term):
    """Documents containing a surface word, via the shared inverted index.

    The word is preprocessed with the sidebar settings (e.g. stemmed); if that
    gives several index terms (a hyphenated word that is split), a document
    must contain all of them. Returns {doc_id: tf}.
    """
    processed = ctx.preprocess(term)
    if not processed:
        return {}
    postings = [ctx.index.postings.get(p, {}) for p in processed]
    common = set(postings[0]).intersection(*postings[1:])
    return {d: sum(p[d] for p in postings) for d in common}


def tolerant_search(ctx, tindex, query, fallback, **kw):
    """Expand each query word, OR the expansions, AND the words together."""
    rows, per_word = [], []
    for word in query.lower().split():
        method, terms = tindex.expand(word, fallback=fallback, **kw)
        docs = {}
        for t in terms:
            for d, tf in docs_for_term(ctx, t).items():
                docs[d] = docs.get(d, 0) + tf
        per_word.append(docs)
        rows.append({"Query word": word, "Method": method,
                     "Expanded / corrected to": ", ".join(terms[:12])
                     + (f" ... (+{len(terms) - 12})" if len(terms) > 12 else "") or "-",
                     "Documents": len(docs)})
    if not per_word:
        return rows, []
    common = set(per_word[0]).intersection(*per_word[1:])
    ranked = sorted(((d, sum(p[d] for p in per_word)) for d in common),
                    key=lambda x: (-x[1], x[0]))
    return rows, ranked


def doc_table(ctx, ranked, limit=20):
    return pd.DataFrame([(ctx.names[d], score) for d, score in ranked[:limit]],
                        columns=["Document", "Matching occurrences"])


# --------------------------------------------------------------------------
# Evaluation (cached: brute-force edit distance over the vocabulary is slow)
# --------------------------------------------------------------------------

@st.cache_data(max_entries=8, show_spinner="Running the evaluation queries...")
def run_evaluation(signature, k, jaccard_min, max_edit, transpositions, _tindex, _df):
    rows, skipped = evaluate(_tindex, EVAL_QUERIES, jaccard_min=jaccard_min,
                             max_edit=max_edit, transpositions=transpositions, repeats=3)
    sweep = parameter_sweep(_df, EVAL_QUERIES, max_edit=max_edit)
    return rows, [q.query for q in skipped], sweep


def eval_inference(rows, summary, sweep, jaccard_min):
    """Inference text generated from the measured results."""
    corr = {s["Method"]: s for s in summary if s["Task"] == "correction"}
    wild = [r for r in rows if r["Kind"] == "wildcard"]
    kg, bf, sx = (corr.get(m) for m in ("k-gram + edit distance",
                                        "brute-force edit distance", "Soundex (IIR)"))
    lines = []
    if kg and bf:
        speed = bf["Median ms"] / kg["Median ms"] if kg["Median ms"] else float("nan")
        lines.append(
            f"- **k-gram filtering vs brute force:** top-1 accuracy {kg['Top-1 accuracy']:.0%} vs "
            f"{bf['Top-1 accuracy']:.0%}; the k-gram method computed about "
            f"{kg['Avg candidates']:.0f} edit distances per query instead of "
            f"{bf['Avg candidates']:.0f} and was about {speed:.0f}x faster (median).")
        miss = sorted({r["Query"] for r in rows if r["Method"] == "k-gram + edit distance"
                       and not r["Top5"]
                       and any(b["Query"] == r["Query"] and b["Top5"] for b in rows
                               if b["Method"] == "brute-force edit distance")})
        if miss:
            lines.append(f"- **Cost of the Jaccard filter (threshold {jaccard_min}):** brute "
                         f"force found the right word but the k-gram method did not for: "
                         f"{', '.join(miss)}. Short words and errors spread across the word "
                         "share few k-grams, so the right word falls below the threshold.")
    if sx:
        only_sx = sorted({r["Query"] for r in rows if r["Method"] == "Soundex (IIR)"
                          and r["Top5"]
                          and not any(o["Query"] == r["Query"] and o["Top5"] for o in rows
                                      if o["Method"] != "Soundex (IIR)")})
        lines.append(f"- **Soundex:** right word in the top 5 for "
                     f"{sx['Found in top 5 / matches']:.0%} of queries (words sharing the "
                     "query's code are ordered by edit distance, so the top 5 is meaningful)"
                     + (f"; it was the only method to find: {', '.join(only_sx)}" if only_sx else "")
                     + ". It fails when the first letter is wrong (kompyuter, filips) and "
                     "returns many unrelated words with the same code.")
    if wild:
        used = [r for r in wild if not r.get("FullScan")]
        scans = [r["Query"] for r in wild if r.get("FullScan")]
        fp_q = [r["Query"] for r in used if r["FalsePositives"]]
        lines.append(
            f"- **Wildcards:** {sum(r['Top5'] for r in wild)}/{len(wild)} queries returned the "
            f"intended word and every match fits its pattern. For the {len(used)} queries that "
            f"used the k-gram index, the AND produced "
            f"{sum(r['FalsePositives'] for r in used)} false positive(s)"
            + (f" (in {', '.join(fp_q)})" if fp_q else "")
            + ", all removed by the post-filter."
            + (f" {', '.join(scans)} had no literal piece of length k, so the whole vocabulary "
               "had to be checked (slower; k=2 or a permuterm index avoids this)." if scans else ""))
    if sweep:
        best = max(sweep, key=lambda s: (s["Top-1 accuracy"], -s["Avg edit-distance computations"]))
        lines.append(f"- **Parameter sweep:** the best top-1 accuracy was "
                     f"{best['Top-1 accuracy']:.0%} at k={best['k']}, Jaccard threshold "
                     f"{best['Jaccard threshold']}. A lower threshold keeps more candidates "
                     "(higher recall, more edit-distance work); a higher one is faster but "
                     "loses corrections.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

def render(ctx):
    st.subheader("Tolerant retrieval: wildcards, spelling correction, Soundex")
    st.caption(
        "How the system handles imperfect queries. The tolerant indexes are built over the "
        "unstemmed, lowercased words of the collection; every word they return is then "
        "preprocessed with the sidebar settings and looked up in the shared inverted index.")

    c1, c2, c3, c4 = st.columns(4)
    k = c1.selectbox("k (k-gram size)", [2, 3, 4], index=1, key="pe_k")
    jac = c2.slider("Jaccard threshold", 0.0, 0.9, 0.3, 0.05, key="pe_jaccard")
    max_edit = c3.selectbox("Max edit distance", [1, 2, 3], index=1, key="pe_max_edit")
    transp = c4.checkbox("Count a transposition as 1 edit", value=False, key="pe_transp",
                         help="Damerau (optimal string alignment) variant: cat -> act = 1.")
    kw = dict(jaccard_min=jac, max_edit=max_edit, transpositions=transp)

    tindex = get_index(ctx, k)
    st.dataframe(pd.DataFrame([{
        "Surface words (vocabulary)": len(tindex.df),
        f"Distinct {k}-grams": len(tindex.kgram),
        "Soundex codes (IIR)": len(tindex.soundex["iir"]),
        "Index terms in shared index": ctx.index.vocab_size,
        "Build time (ms)": round(tindex.build_ms, 1),
    }]), hide_index=True)

    # ---- 1. Combined tolerant search --------------------------------------
    st.markdown("#### 1. Tolerant search")
    st.caption("Each word is handled on its own: a word with `*` is a wildcard, a known word is "
               "used as is, and an unknown word is corrected. The expansions of one word are "
               "ORed; the words are ANDed.")
    a, b = st.columns([3, 1])
    query = a.text_input("Query", "gavernment elect*", key="pe_query")
    fallback = b.radio("Correct unknown words with", ["edit", "soundex", "none"],
                       format_func={"edit": "Edit distance", "soundex": "Soundex",
                                    "none": "No correction"}.get, key="pe_fallback")
    if query.strip():
        words, ranked = tolerant_search(ctx, tindex, query, fallback, **kw)
        st.dataframe(pd.DataFrame(words), hide_index=True)
        if ranked:
            st.markdown(f"**{len(ranked)} document(s) match all words**")
            st.dataframe(doc_table(ctx, ranked), hide_index=True)
        else:
            st.warning("No document contains every (expanded) query word.")
        exact = ctx.ir.search_boolean(ctx.index, ctx.preprocess(query.replace("*", "")), "AND")
        st.caption(f"Without tolerant retrieval (plain Boolean AND on the same words, `*` "
                   f"removed): {len(exact)} document(s).")

    # ---- 2. Wildcard queries ----------------------------------------------
    st.markdown("#### 2. Wildcard query with the k-gram index")
    st.caption(f"The pattern is padded with `$`, split at `*`, and the {k}-grams of the literal "
               "pieces are ANDed. That gives a superset of the answer, so every candidate is "
               "checked against the pattern (post-filter).")
    pattern = st.text_input("Wildcard pattern", "pr*s*nt", key="pe_wild")
    if pattern.strip():
        if "*" not in pattern:
            st.info("Add at least one `*` (e.g. `ret*val`, `*tion`, `elect*`).")
        else:
            r = tindex.wildcard(pattern)
            if r.full_scan:
                st.warning(f"No literal piece of `{r.pattern}` is {k} characters long (with "
                           "`$`), so there is no k-gram to filter on and the whole vocabulary "
                           "is checked. Try k=2.")
            else:
                st.markdown("**k-grams ANDed:** " + "  AND  ".join(f"`{g}`" for g in r.query_kgrams))
                st.dataframe(pd.DataFrame(sorted(r.gram_sizes.items(), key=lambda x: x[1]),
                                          columns=["k-gram", "Terms in postings list"]),
                             hide_index=True)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Candidates after AND", len(r.candidates))
            m2.metric("False positives removed", len(r.false_positives))
            m3.metric("Matches", len(r.matches))
            m4.metric("Time (ms)", f"{r.elapsed_ms:.2f}")
            x, y = st.columns(2)
            x.markdown("**Matching terms**")
            x.dataframe(pd.DataFrame([(t, tindex.df[t]) for t in r.matches],
                                     columns=["Term", "df"]), hide_index=True, height=240)
            y.markdown("**False positives (removed by post-filter)**")
            y.dataframe(pd.DataFrame({"Term": r.false_positives[:200]}), hide_index=True,
                        height=240)
            ranked = {}
            for t in r.matches:
                for d, tf in docs_for_term(ctx, t).items():
                    ranked[d] = ranked.get(d, 0) + tf
            with st.expander(f"Documents for `{r.pattern}` ({len(ranked)})"):
                st.dataframe(doc_table(ctx, sorted(ranked.items(), key=lambda x: (-x[1], x[0])),
                                       limit=100), hide_index=True)

    # ---- 3. Spelling correction -------------------------------------------
    st.markdown("#### 3. Spelling correction: k-gram candidates + edit distance")
    st.caption("1) find every term sharing a k-gram with the query, 2) keep those with "
               "Jaccard(k-grams) >= threshold, 3) compute Levenshtein distance only for them, "
               "4) rank by distance, then by document frequency (the more common word wins).")
    word = st.text_input("Misspelled word", "parliment", key="pe_spell")
    if word.strip():
        sr = tindex.correct(word, **kw)
        bf, n_bf, bf_ms = tindex.correct_bruteforce(word, max_edit=max_edit,
                                                    transpositions=transp)
        if sr.in_vocabulary:
            st.info(f"`{sr.query}` is already in the vocabulary. Isolated-word correction "
                    "cannot tell whether a real word was a typo (e.g. *form* for *from*).")
        st.markdown("**Query k-grams:** " + " ".join(f"`{g}`" for g in sr.query_kgrams))
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Terms sharing a k-gram", sr.terms_sharing_a_kgram)
        m2.metric("Edit distances computed", sr.edit_computations)
        m3.metric("Best suggestion", sr.best or "none")
        m4.metric("Time (ms)", f"{sr.elapsed_ms:.2f}")
        cand = pd.DataFrame([{
            "Term": c.term, "Shared k-grams": c.shared_kgrams, "Jaccard": round(c.jaccard, 3),
            "Edit distance": c.edit_distance, "df": c.df,
            "Status": ("suggested" if c.kept else
                       "edit distance too large" if c.edit_distance is not None
                       else "below Jaccard threshold")} for c in sr.candidates[:30]])
        st.dataframe(cand, hide_index=True)
        st.caption(f"Showing up to 30 of {len(sr.candidates)} candidates. Brute force (edit "
                   f"distance to all {n_bf} terms) suggests: {', '.join(bf) or 'none'} "
                   f"in {bf_ms:.1f} ms, vs {sr.elapsed_ms:.2f} ms with the k-gram filter.")
        options = [c.term for c in sr.candidates if c.edit_distance is not None][:15] or bf[:5]
        if options:
            target = st.selectbox("Show the edit-distance matrix against", options,
                                  key="pe_matrix_target")
            dist, m = levenshtein(sr.query, target, transp, return_matrix=True)
            # numbered labels: letters repeat ("committee"), column names must be unique
            mat = pd.DataFrame(m, index=["0 ε"] + [f"{i} {c}" for i, c in enumerate(sr.query, 1)],
                               columns=["0 ε"] + [f"{j} {c}" for j, c in enumerate(target, 1)])
            st.markdown(f"`{sr.query}` → `{target}`: distance **{dist}**. Cell (i, j) is the "
                        "distance between the first i letters of the query and the first j "
                        "letters of the term; the answer is the bottom-right cell.")
            st.dataframe(mat)

    # ---- 4. Soundex ------------------------------------------------------
    st.markdown("#### 4. Phonetic matching with Soundex")
    st.caption("Each word is reduced to a 4-character code so that words that sound alike get "
               "the same code. The lecture/IIR version and the US-census ('American') version "
               "differ in two details, shown below.")
    name = st.text_input("Word or name", "smyth", key="pe_soundex")
    if name.strip():
        x, y = st.columns(2)
        for col, variant, label in ((x, "iir", "IIR / lecture algorithm"),
                                    (y, "american", "American Soundex")):
            steps = soundex_steps(name, variant)
            col.markdown(f"**{label}**")
            if not steps:
                col.warning("No letters to encode.")
                continue
            col.dataframe(pd.DataFrame(steps, columns=["Step", "Value"]), hide_index=True)
            if variant == "iir":
                pr = tindex.phonetic(name, "iir")
                col.dataframe(pd.DataFrame(pr.matches[:30],
                                           columns=["Term with same code", "Edit distance", "df"]),
                              hide_index=True)
                col.caption(f"{len(pr.matches)} term(s) share code {pr.code}.")
            else:
                same = sorted(tindex.soundex["american"].postings.get(steps[-1][1], set()))
                col.dataframe(pd.DataFrame({"Term with same code": same[:30]}), hide_index=True)
                col.caption(f"{len(same)} term(s) share code {steps[-1][1]}.")
        st.caption("Example: *Skill* is S240 in the IIR version but S400 in American Soundex, "
                   "where the first letter's code (S=2) also absorbs the following k=2.")

    # ---- 5. Evaluation ---------------------------------------------------
    st.markdown("#### 5. Evaluation on labelled imperfect queries")
    st.caption(f"{len(EVAL_QUERIES)} queries with a known intended word: spelling errors "
               "(substitution, insertion, deletion, transposition, several edits, real-word "
               "error), names typed by sound, and wildcards. Every corrector is run on every "
               "spelling/name query so they can be compared. Times are medians of 3 runs. "
               "The queries were chosen for the sample BBC dataset.")
    if st.button("Run evaluation", key="pe_run_eval"):
        sig = (tuple(ctx.names), ctx.opts.hyphen, ctx.opts.stopwords)
        st.session_state["pe_eval"] = run_evaluation(sig, k, jac, max_edit, transp,
                                                     tindex, tindex.df)
        st.session_state["pe_eval_params"] = (k, jac, max_edit, transp)
    if "pe_eval" in st.session_state:
        rows, skipped, sweep = st.session_state["pe_eval"]
        pk, pj, pm, pt = st.session_state["pe_eval_params"]
        if (pk, pj, pm, pt) != (k, jac, max_edit, transp):
            st.caption("Settings changed since this run; click **Run evaluation** again.")
        if skipped:
            st.warning("Skipped (intended word not in this collection's vocabulary): "
                       + ", ".join(skipped))
        if rows:
            summary = summarise(rows)
            st.markdown("**Summary**")
            st.dataframe(pd.DataFrame(summary).style.format(precision=3, na_rep="-"),
                         hide_index=True)
            st.caption(f"Settings: k={pk}, Jaccard >= {pj}, max edit distance {pm}, "
                       f"transposition = {'1 edit' if pt else '2 edits'}, "
                       f"{len(tindex.df)} vocabulary terms.")
            with st.expander("Per-query results", expanded=True):
                st.dataframe(pd.DataFrame(rows).rename(columns={"ms": "Median ms"})
                             .style.format(precision=3, na_rep="-"), hide_index=True)
            with st.expander("Parameter sweep: k and Jaccard threshold (spelling/name queries)"):
                st.dataframe(pd.DataFrame(sweep).style.format(precision=3), hide_index=True)
            st.info("**Inference (measured):**\n\n" + eval_inference(rows, summary, sweep, pj))

    # ---- Overall inference ----------------------------------------------
    st.info(
        "**Inference: how tolerant is the system?** It handles single-letter typos, "
        "missing or doubled letters, and partly known words (wildcards) well. Ranking by edit "
        "distance and then document frequency picks the common word when several are equally "
        "close. **Limitations:** (1) isolated-word correction cannot fix real-word errors "
        "(*spot* for *sport*, *form* for *from*); (2) plain Levenshtein counts a transposition "
        "as 2 edits, so *recieve* ties with other words; (3) the Jaccard filter drops short "
        "words and errors spread across the word; (4) Soundex keeps the first letter, so a "
        "wrong first letter always fails, and one code covers many unrelated words; "
        "(5) the vocabulary is the corpus itself, so a word the corpus never uses cannot be "
        "suggested. **Improvements:** context-sensitive correction (try each correction and "
        "keep the one with most hits, or use biwords), weighted edit distance for keyboard "
        "neighbours, the Damerau transposition option above, a permuterm index or k=2 for "
        "short wildcard pieces, and Double Metaphone instead of Soundex.")
