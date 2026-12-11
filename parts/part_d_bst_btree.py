"""
Part D - BST vs B-Tree dictionary search.

Stores the vocabulary of the shared inverted index (Part A) in two dictionary
structures and compares how much work a lookup costs in each:
  * an unbalanced Binary Search Tree
  * a B-Tree of minimum degree t
The tree code lives in parts/dict_trees.py; this file is only the UI.
"""
import math
import random
import time

import pandas as pd
import streamlit as st

from parts.dict_trees import BST, BTree

TITLE = "Part D - BST vs B-Tree"

ORDERS = {
    "Alphabetical (sorted)": "sorted",
    "Random shuffle": "random",
    "Document order (first occurrence)": "doc",
}


# --------------------------------------------------------------------------
# Building (cached: a sorted-order BST costs O(n^2) to build)
# --------------------------------------------------------------------------

def insertion_order(ctx, order, seed=42):
    if order == "sorted":
        return sorted(ctx.index.postings)
    if order == "random":
        terms = sorted(ctx.index.postings)
        random.Random(seed).shuffle(terms)
        return terms
    # first time each term appears while reading documents in order
    return list(dict.fromkeys(t for d in sorted(ctx.tokens) for t in ctx.tokens[d]))


@st.cache_resource(max_entries=12, show_spinner="Building BST and B-Tree...")
def build_trees(terms, t, signature, _postings):
    """terms: tuple in insertion order. `signature` identifies the index so a
    rebuilt index is not served stale trees; `_postings` is not hashed."""
    t0 = time.perf_counter()
    bst = BST()
    for term in terms:
        bst.insert(term, _postings[term])
    bst_ms = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    btree = BTree(t)
    for term in terms:
        btree.insert(term, _postings[term])
    btree_ms = (time.perf_counter() - t0) * 1000
    return bst, btree, bst_ms, btree_ms


def get_trees(ctx, order, t):
    terms = tuple(insertion_order(ctx, order))
    sig = (len(ctx.docs), tuple(sorted(ctx.index.doc_len.items())))
    return build_trees(terms, t, sig, ctx.index.postings)


def benchmark(tree, terms, misses):
    """Average/max work for every successful and some unsuccessful lookups."""
    hit = [tree.search(w) for w in terms]
    miss = [tree.search(w) for w in misses]
    t0 = time.perf_counter()
    for w in terms:
        tree.search(w)
    us = (time.perf_counter() - t0) * 1e6 / max(len(terms), 1)
    return {
        "Avg comparisons (hit)": sum(r.comparisons for r in hit) / max(len(hit), 1),
        "Max comparisons": max((r.comparisons for r in hit + miss), default=0),
        "Avg comparisons (miss)": sum(r.comparisons for r in miss) / max(len(miss), 1),
        "Avg nodes visited": sum(r.nodes_visited for r in hit) / max(len(hit), 1),
        "Avg time / lookup (µs)": us,
    }


DEFAULT_QUERIES = ("election, government, film, football, technology, market, music, "
                   "minister, mobile, year, aaa, zebra, xyzzy")


def retrieve_docs(postings, names):
    """Document retrieval for a found term: postings -> [(doc name, tf)],
    most frequent first. This is the operation timed as 'retrieval time'."""
    return [(names[d], tf) for d, tf in sorted(postings.items(), key=lambda x: (-x[1], x[0]))]


def _per_call_us(fn, repeats, rounds=5):
    """Median over `rounds` of the mean time per call (µs) of `repeats` calls.
    The median of several rounds is robust to one-off pauses (GC, other apps)."""
    per_round = max(repeats // rounds, 1)
    samples = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(per_round):
            fn()
        samples.append((time.perf_counter() - t0) * 1e6 / per_round)
    samples.sort()
    return samples[len(samples) // 2]


def time_queries(trees, terms, names, repeats=500):
    """Time search and retrieval for every term in every tree.
    trees: {label: tree}. Returns one row (dict) per term with, per tree,
    search µs, retrieval µs, total µs, comparisons and nodes visited."""
    rows = []
    for term in terms:
        results = {label: tree.search(term) for label, tree in trees.items()}
        first = next(iter(results.values()))
        row = {"Term": term, "Found": first.found,
               "Documents (df)": len(first.value) if first.found else 0,
               # both trees must agree: same found flag and the same postings
               "Results match": all(r.found == first.found and r.value == first.value
                                    for r in results.values())}
        for label, tree in trees.items():
            r = results[label]
            search_us = _per_call_us(lambda: tree.search(term), repeats)
            if r.found:
                postings = r.value
                retr_us = _per_call_us(lambda: retrieve_docs(postings, names), repeats)
            else:
                retr_us = 0.0
            row[f"{label} search (µs)"] = search_us
            row[f"{label} retrieval (µs)"] = retr_us
            row[f"{label} total (µs)"] = search_us + retr_us
            row[f"{label} comparisons"] = r.comparisons
            row[f"{label} nodes visited"] = r.nodes_visited
        labels = list(trees)
        a, b = (row[f"{x} search (µs)"] for x in labels[:2])
        row["Faster search"] = labels[0] if a < b else labels[1]
        rows.append(row)
    return rows


def short_path(path, limit=12):
    if len(path) <= limit:
        return " → ".join(path)
    head = " → ".join(path[: limit // 2])
    tail = " → ".join(path[-limit // 2:])
    return f"{head} → … ({len(path) - limit} more) … → {tail}"


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

def render(ctx):
    st.subheader("BST vs B-Tree dictionary search")
    st.caption(
        "The vocabulary of the inverted index is stored in a Binary Search Tree and in a "
        "B-Tree. Pick an insertion order and a B-Tree degree, then look up terms and compare "
        "how many comparisons and node visits each structure needs."
    )
    n = ctx.index.vocab_size
    if n == 0:
        st.warning("The index is empty. Add documents first.")
        return

    c1, c2 = st.columns([2, 1])
    order_label = c1.radio("Insertion order", list(ORDERS), horizontal=True, key="pd_order")
    t = c2.slider("B-Tree minimum degree t", 2, 32, 3, key="pd_t",
                  help="Each node holds between t-1 and 2t-1 keys (the root may hold fewer).")
    order = ORDERS[order_label]
    bst, btree, bst_ms, btree_ms = get_trees(ctx, order, t)

    # ---- 1. structure ----------------------------------------------------
    st.markdown("#### 1. Structure after inserting the vocabulary")
    best_bst = math.ceil(math.log2(n + 1))
    worst_bt = math.floor(math.log((n + 1) / 2, t)) + 1 if n > 1 else 1
    st.dataframe(pd.DataFrame([
        {"Structure": "Binary Search Tree", "Terms": bst.size, "Nodes": bst.node_count(),
         "Height (levels)": bst.height(), "Reference height": f"best case {best_bst}",
         "Build time (ms)": round(bst_ms, 1)},
        {"Structure": f"B-Tree (t={t})", "Terms": btree.size, "Nodes": btree.node_count(),
         "Height (levels)": btree.height(), "Reference height": f"worst case {worst_bt}",
         "Build time (ms)": round(btree_ms, 1)},
    ]), hide_index=True)
    with st.expander("Top levels of the B-Tree"):
        for depth, nodes in enumerate(btree.levels()):
            shown = " | ".join("[" + ", ".join(k[:3] + (["…"] if len(k) > 3 else [])) + "]"
                               for k in nodes)
            st.text(f"Level {depth + 1}: {shown}")

    # ---- 2. single lookup ------------------------------------------------
    st.markdown("#### 2. Look up a term")
    query = st.text_input("Term (preprocessed with the sidebar settings)", "election",
                          key="pd_query")
    for term in dict.fromkeys(ctx.preprocess(query)) if query else []:
        rb, rt = bst.search(term), btree.search(term)
        st.markdown(f"**`{term}`** — {'found' if rb.found else 'not in the dictionary'}")
        a, b = st.columns(2)
        for col, name, r in ((a, "BST", rb), (b, f"B-Tree (t={t})", rt)):
            col.metric(f"{name}: comparisons", r.comparisons,
                       help=f"Nodes visited: {r.nodes_visited}")
            col.caption(f"Nodes visited: {r.nodes_visited}")
            col.caption("Path: " + short_path(r.path))
        if rb.found:
            rows = sorted(rb.value.items(), key=lambda x: -x[1])
            st.dataframe(pd.DataFrame([(ctx.names[d], tf) for d, tf in rows],
                                      columns=["Document", "tf"]),
                         hide_index=True, height=min(35 * len(rows) + 38, 250))

    # ---- 3. prefix (wildcard) search -------------------------------------
    st.markdown("#### 3. Prefix search (wildcard `term*`)")
    st.caption("Both trees keep keys in sorted order, so `elect*` is a range scan over "
               "the keys between `elect` and the next prefix. A hash table cannot do this.")
    prefix = st.text_input("Prefix", "elect", key="pd_prefix").strip().rstrip("*")
    if ctx.opts.lowercase:
        prefix = prefix.lower()
    if prefix:
        kb, vb = bst.prefix_search(prefix)
        kt, vt = btree.prefix_search(prefix)
        a, b = st.columns(2)
        a.metric("BST: nodes visited", vb)
        b.metric("B-Tree: nodes visited", vt)
        st.write(f"{len(kb)} matching terms:", ", ".join(kb[:60]) + (" …" if len(kb) > 60 else ""))
        if kb != kt:
            st.error("BST and B-Tree returned different matches - this is a bug.")

    # ---- 4. query timing experiment --------------------------------------
    st.markdown("#### 4. Query timing experiment")
    st.caption(
        "Each query is preprocessed with the sidebar settings, then searched in both trees. "
        "**Search time** = finding the term in the tree. **Retrieval time** = turning the "
        "found term's postings into a ranked list of document names (the same operation for "
        "both trees). Each figure is the median of 5 rounds of repeated calls; tree build "
        "time is excluded."
    )
    q1, q2 = st.columns([3, 1])
    raw = q1.text_area("Queries (comma-separated)", DEFAULT_QUERIES, key="pd_queries",
                       height=80)
    repeats = q2.number_input("Repetitions per query", 50, 5000, 500, step=50,
                              key="pd_repeats")
    query_terms, skipped = [], []
    for q in (x.strip() for x in raw.split(",")):
        if not q:
            continue
        processed = ctx.preprocess(q)
        if processed:
            query_terms.extend(processed)
        else:
            skipped.append(q)
    query_terms = list(dict.fromkeys(query_terms))
    if skipped:
        st.caption("Removed by preprocessing (e.g. stop words): " + ", ".join(skipped))

    bst_label, bt_label = "BST", f"B-Tree (t={t})"
    run_key = (tuple(query_terms), order, t, int(repeats), n)
    rerun = st.button("Re-run timing", key="pd_rerun")
    if rerun or st.session_state.get("pd_timing_key") != run_key:
        with st.spinner("Timing queries..."):
            st.session_state["pd_timing"] = time_queries(
                {bst_label: bst, bt_label: btree}, query_terms, ctx.names, int(repeats))
        st.session_state["pd_timing_key"] = run_key
    timing = pd.DataFrame(st.session_state["pd_timing"])

    if timing.empty:
        st.warning("No query terms left after preprocessing.")
    else:
        if not timing["Results match"].all():
            st.error("The BST and B-Tree returned different results for some term - bug.")
        cols = ["Term", "Found", "Documents (df)"] + [
            f"{s} {m}" for s in (bst_label, bt_label)
            for m in ("search (µs)", "retrieval (µs)", "total (µs)", "comparisons")
        ] + ["Faster search", "Results match"]
        st.dataframe(timing[cols].style.format(precision=2), hide_index=True)

        found = timing[timing["Found"]]
        summary = []
        for label in (bst_label, bt_label):
            summary.append({
                "Structure": label,
                "Mean search, all queries (µs)": timing[f"{label} search (µs)"].mean(),
                "Mean retrieval, found terms (µs)":
                    found[f"{label} retrieval (µs)"].mean() if len(found) else 0.0,
                "Mean total (µs)": timing[f"{label} total (µs)"].mean(),
                "Mean comparisons": timing[f"{label} comparisons"].mean(),
                "Queries with faster search": int((timing["Faster search"] == label).sum()),
            })
        summary = pd.DataFrame(summary)
        st.markdown("**Overall comparison**")
        st.dataframe(summary.style.format(precision=2), hide_index=True)
        st.caption(
            f"Setup: {n:,} vocabulary terms · insertion order: {order_label} · B-Tree minimum "
            f"degree t={t} (up to {2 * t - 1} keys per node) · {len(timing)} query terms "
            f"({len(found)} found, {len(timing) - len(found)} not found) · {int(repeats)} "
            f"repetitions per query. Timings vary between runs and machines."
        )
        st.bar_chart(timing.set_index("Term")[[f"{bst_label} search (µs)",
                                               f"{bt_label} search (µs)"]],
                     stack=False, y_label="Search time per lookup (µs)")

        bs, ts = summary["Mean search, all queries (µs)"]
        br, tr = summary["Mean retrieval, found terms (µs)"]
        faster, slower = (bst_label, bt_label) if bs < ts else (bt_label, bst_label)
        ratio = max(bs, ts) / max(min(bs, ts), 1e-9)
        bc, tc = summary["Mean comparisons"]
        if (bs < ts) == (bc < tc):
            why = (f"This follows the comparison counts: {bc:.1f} (BST) vs {tc:.1f} (B-Tree) "
                   f"on average, so the structure doing less work per lookup wins.")
        else:
            why = (f"This is despite the {faster} making more comparisons ({bc:.1f} BST vs "
                   f"{tc:.1f} B-Tree on average). When the BST is reasonably balanced, each of "
                   f"its steps is just one comparison and a pointer jump, while each B-Tree "
                   f"step also runs a binary search inside a node, which costs more in Python. "
                   f"The B-Tree's real advantages are a guaranteed height and fewer node visits "
                   f"(disk reads) when the dictionary lives on disk, not raw in-memory speed.")
        st.info(
            f"**Inference (timing):** With {order_label.lower()} insertion and t={t}, "
            f"the **{faster}** was faster at search on this workload: a mean of "
            f"{min(bs, ts):.2f} µs per lookup against {max(bs, ts):.2f} µs for the {slower} "
            f"({ratio:.1f}×). {why} Retrieval time is essentially the same for both "
            f"({br:.2f} vs {tr:.2f} µs), because once a term is found both trees point to the "
            f"same postings list, so the dictionary structure only affects the search step. "
            f"Switch the insertion order to compare: the BST's time depends heavily on it, "
            f"while the B-Tree's barely changes. These are in-memory Python timings for one "
            f"dataset; a single run or query should not be treated as proof that one tree is "
            f"always faster."
        )

    # ---- 5. benchmark over the whole vocabulary --------------------------
    st.markdown("#### 5. Benchmark: look up every term")
    st.caption("Every vocabulary term is looked up (successful searches), plus the same "
               "number of terms that are not in the dictionary (unsuccessful searches), "
               "for each insertion order.")
    # This scans the whole vocabulary for 6 trees, which takes seconds. Keep the
    # result for this index and t, so typing in any other tab does not redo it.
    bench_key = (n, t, ctx.opts, tuple(sorted(ctx.index.doc_len.items())))
    if st.session_state.get("pd_bench_key") != bench_key:
        with st.spinner("Benchmarking every term..."):
            rows = []
            for label, o in ORDERS.items():
                b_tree, bt_tree, _, _ = get_trees(ctx, o, t)
                terms = sorted(ctx.index.postings)
                misses = [w + "~" for w in terms]
                for name, tree in (("BST", b_tree), (f"B-Tree (t={t})", bt_tree)):
                    rows.append({"Insertion order": label, "Structure": name,
                                 "Height": tree.height(), **benchmark(tree, terms, misses)})
            st.session_state["pd_bench"] = rows
            st.session_state["pd_bench_key"] = bench_key
    rows = st.session_state["pd_bench"]
    bench = pd.DataFrame(rows)
    st.dataframe(bench.style.format(precision=1), hide_index=True)
    chart = bench.pivot(index="Insertion order", columns="Structure",
                        values="Avg comparisons (hit)")
    st.bar_chart(chart, stack=False, y_label="Avg comparisons per successful lookup")

    with st.expander("Effect of the B-Tree degree t (random insertion order)"):
        deg_key = bench_key[0:1] + bench_key[2:]   # does not depend on the t slider
        if st.session_state.get("pd_deg_key") != deg_key:
            deg_rows = []
            for tt in (2, 3, 5, 10, 20, 32):
                _, bt_tree, _, _ = get_trees(ctx, "random", tt)
                r = benchmark(bt_tree, sorted(ctx.index.postings), [])
                deg_rows.append({"t": tt, "Height": bt_tree.height(),
                                 "Nodes": bt_tree.node_count(),
                                 "Avg nodes visited": r["Avg nodes visited"],
                                 "Avg comparisons": r["Avg comparisons (hit)"]})
            st.session_state["pd_deg"] = deg_rows
            st.session_state["pd_deg_key"] = deg_key
        deg_rows = st.session_state["pd_deg"]
        st.dataframe(pd.DataFrame(deg_rows).style.format(precision=1), hide_index=True)
        st.caption("Larger t → fewer, wider nodes → fewer node visits (disk reads), while "
                   "the total number of key comparisons stays close to log₂ n.")

    # ---- inference -------------------------------------------------------
    def cell(order_label, structure_prefix, col):
        m = bench[(bench["Insertion order"] == order_label)
                  & bench["Structure"].str.startswith(structure_prefix)]
        return m[col].iloc[0]

    s_bst = cell("Alphabetical (sorted)", "BST", "Avg comparisons (hit)")
    r_bst = cell("Random shuffle", "BST", "Avg comparisons (hit)")
    s_bt = cell("Alphabetical (sorted)", "B-Tree", "Avg comparisons (hit)")
    s_bt_nodes = cell("Alphabetical (sorted)", "B-Tree", "Avg nodes visited")
    st.info(
        f"**Inference:** With {n:,} terms, the BST's cost depends entirely on insertion order. "
        f"Inserting terms alphabetically turns it into a linked list (height "
        f"{cell('Alphabetical (sorted)', 'BST', 'Height'):,}), so a lookup averages "
        f"{s_bst:,.0f} comparisons, against {r_bst:.1f} when the terms arrive in random order "
        f"(near the best case of about log₂ n ≈ {math.log2(n):.1f}). The B-Tree balances itself: "
        f"it averages {s_bt:.1f} comparisons whatever the order, and visits only "
        f"{s_bt_nodes:.1f} nodes per lookup, because each node holds up to {2 * t - 1} keys. "
        f"Fewer node visits is what matters when the dictionary lives on disk, which is why "
        f"real search engines use B-Trees (or B+ Trees) for large vocabularies. Both trees also "
        f"answer prefix / wildcard queries as a range scan, which a hash-table dictionary cannot."
    )
