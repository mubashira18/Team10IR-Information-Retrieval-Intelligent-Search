"""
Information Retrieval System - GROUP 10 (Assignment 1)
Part A: Streamlit end-to-end workflow (upload -> preprocess -> index -> search).

Run with:  streamlit run app.py

Other parts (B, C, D, E, G) plug in as extra tabs: add a file
parts/part_<letter>_<topic>.py (see parts/_template.py). No change to this
file is needed.
"""
import html
import os

import pandas as pd
import streamlit as st

import ir_core as ir
import parts

APP_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(APP_DIR, "dataset")

st.set_page_config(
    page_title="Information retrieval system - Group 10",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
h1 {font-weight: 750; letter-spacing: -0.5px; margin-bottom: 0;}
div[data-testid="stMetric"] {
    background: #F3F5FA; border: 1px solid #E3E7F0; border-radius: 14px; padding: 12px 16px;
}
.step-card {
    background: #F3F5FA; border: 1px solid #E3E7F0; border-radius: 14px;
    padding: 18px 20px; height: 100%;
}
.step-num {
    color: #4F46E5; font-weight: 700; font-size: 0.8rem; text-transform: uppercase;
    letter-spacing: 0.5px; margin-bottom: 4px;
}
.step-card h4 {margin: 0 0 4px 0; padding: 0;}
.step-card p {margin: 0; color: #4B5563; font-size: 0.93rem;}
button[data-baseweb="tab"] {font-size: 1rem; padding: 10px 16px;}
.chip {
    display: inline-block; background: #EEF0FF; color: #3730A3; border-radius: 8px;
    padding: 1px 8px; margin: 2px 3px 2px 0; font-size: 0.86rem; font-family: ui-monospace, monospace;
}
.chip.gone {background: #FDECEC; color: #9B1C1C; text-decoration: line-through;}
.chip.changed {background: #FFF4DB; color: #8A5300;}
.pipe {
    background: #F3F5FA; border: 1px solid #E3E7F0; border-radius: 10px;
    padding: 8px 10px; font-size: 0.85rem; line-height: 1.7;
}
.result-card {
    border: 1px solid #E3E7F0; border-radius: 12px; padding: 12px 16px; margin-bottom: 10px;
}
.result-head {display: flex; justify-content: space-between; align-items: baseline; gap: 12px;}
.result-title {font-weight: 650; font-size: 1.02rem;}
.badge {
    background: #E8EAF2; color: #374151; border-radius: 6px; padding: 1px 7px;
    font-size: 0.75rem; text-transform: uppercase; margin-left: 6px;
}
.score {color: #4F46E5; font-weight: 650; font-size: 0.9rem; white-space: nowrap;}
.snippet {color: #374151; font-size: 0.92rem; margin-top: 6px; line-height: 1.5;}
.snippet mark {background: #FFF1A8; padding: 0 2px; border-radius: 3px;}
.hint {color: #6B7280; font-size: 0.9rem;}
</style>
""",
    unsafe_allow_html=True,
)

DEFAULTS = {"opt_lower": True, "opt_hyphen": "split", "opt_stop": True, "opt_norm": "none"}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("uploader_key", 0)
st.session_state.setdefault("use_sample", False)


def esc(s):
    return html.escape(str(s))


def chips(tokens, limit=60, cls=""):
    shown = "".join(f'<span class="chip {cls}">{esc(t)}</span>' for t in tokens[:limit])
    more = f' <span class="hint">… +{len(tokens) - limit} more</span>' if len(tokens) > limit else ""
    return shown + more if tokens else '<span class="hint">(no tokens left)</span>'


def snippet_html(text, q_terms):
    """ir.make_snippet returns markdown (**bold**, escaped $); turn it into safe HTML."""
    md = ir.make_snippet(text, q_terms, opts).replace("\\$", "$")
    pieces = md.split("**")
    return "".join(f"<mark>{esc(p)}</mark>" if i % 2 else esc(p) for i, p in enumerate(pieces))


# ----------------------------------------------------------------------------
# Cached helpers
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="Reading documents...")
def cached_load(files):
    return ir.load_documents(list(files))


@st.cache_data(show_spinner="Loading the sample dataset...")
def cached_sample():
    return ir.load_folder(SAMPLE_DIR)


@st.cache_data(show_spinner="Preprocessing documents and building the inverted index...")
def cached_build(texts, opts):
    tokens = {i: ir.preprocess(t, opts) for i, t in enumerate(texts)}
    return tokens, ir.InvertedIndex(tokens)


@st.cache_resource(show_spinner="Checking lemmatizer...")
def cached_lemma_ok():
    return ir.lemmatizer_available()


def set_query(q):
    st.session_state["query"] = q


def reset_settings():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


def use_sample():
    st.session_state["use_sample"] = True


def change_documents():
    st.session_state["use_sample"] = False
    st.session_state["uploader_key"] += 1      # gives a fresh, empty uploader


# ----------------------------------------------------------------------------
# Sidebar: preprocessing pipeline
# ----------------------------------------------------------------------------
lemma_ok = cached_lemma_ok()
if st.session_state["opt_norm"] == "lemma" and not lemma_ok:
    st.session_state["opt_norm"] = "none"

with st.sidebar:
    st.header("Preprocessing")
    st.caption(
        "These steps are applied to **every document and to your query**, in this order. "
        "Change one and the index is rebuilt instantly."
    )
    lowercase = st.toggle(
        "Lowercasing", key="opt_lower",
        help="'Apple' and 'apple' become the same term, so case no longer blocks a match.",
    )
    hyphen = st.radio(
        "Hyphen handling",
        ["split", "merge", "keep"],
        key="opt_hyphen",
        format_func={
            "split": "Split  (long-term → long + term)",
            "merge": "Merge  (long-term → longterm)",
            "keep": "Keep as one token  (long-term)",
        }.get,
        help="Decides how words like 'e-mail' or 'long-term' are stored and matched.",
    )
    stopwords = st.toggle(
        "Remove stop words", key="opt_stop",
        help=f"Drops {len(ir.STOPWORDS)} very common words (the, is, of ...) that carry little meaning.",
    )
    normalize = st.radio(
        "Word normalisation",
        ["none", "stem", "lemma"] if lemma_ok else ["none", "stem"],
        key="opt_norm",
        format_func={
            "none": "None",
            "stem": "Stemming (Porter)  - fast, cuts suffixes",
            "lemma": "Lemmatization (WordNet)  - dictionary form",
        }.get,
        help="Stemming: 'elections' → 'elect'. Lemmatization: 'elections' → 'election', 'ran' → 'run'.",
    )
    if not lemma_ok:
        st.caption("Note: lemmatization is off: WordNet data was not found and could not be downloaded.")

    steps = ["Tokenize"]
    if lowercase:
        steps.append("Lowercase")
    steps.append({"split": "Split hyphens", "merge": "Merge hyphens", "keep": "Keep hyphens"}[hyphen])
    if stopwords:
        steps.append("Remove stop words")
    if normalize != "none":
        steps.append({"stem": "Stem", "lemma": "Lemmatize"}[normalize])
    st.markdown("**Current pipeline**")
    st.markdown(f'<div class="pipe">{" → ".join(steps)}</div>', unsafe_allow_html=True)
    st.write("")
    st.button("Reset to defaults", on_click=reset_settings)

opts = ir.PreprocOptions(lowercase, hyphen, stopwords, normalize)

# ----------------------------------------------------------------------------
# Header + Step 1: get documents
# ----------------------------------------------------------------------------
st.title("Information retrieval system - Group 10")
st.caption("Upload documents, choose the preprocessing steps, then search and see every step in between.")

uploads = st.session_state.get(f"uploader_{st.session_state['uploader_key']}") or []
have_docs = bool(uploads) or st.session_state["use_sample"]

if not have_docs:
    st.write("")
    c1, c2, c3 = st.columns(3)
    for col, num, head, body in [
        (c1, 1, "Add documents", "Upload PDF, Word, Excel, CSV or text files, or one .zip of them."),
        (c2, 2, "Choose preprocessing", "Use the sidebar to turn steps on or off. The index updates instantly."),
        (c3, 3, "Search and explore", "Type a query, pick a retrieval model, and see how results were found."),
    ]:
        col.markdown(
            f'<div class="step-card"><div class="step-num">Step {num}</div>'
            f"<h4>{head}</h4><p>{body}</p></div>",
            unsafe_allow_html=True,
        )
    st.write("")

with st.expander(
    "Step 1: Add documents" if not have_docs else "Change documents",
    expanded=not have_docs,
):
    st.file_uploader(
        "Drop files here or click Browse (txt, pdf, docx, xlsx, csv, or a .zip of them). "
        "In Excel/CSV files each row becomes one document.",
        type=list(ir.SUPPORTED_EXT) + ["zip"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state['uploader_key']}",
    )
    if os.path.isdir(SAMPLE_DIR):
        if not have_docs:
            st.markdown('<span class="hint">No files at hand?</span>', unsafe_allow_html=True)
            st.button("Use the sample dataset (60 BBC news articles)", on_click=use_sample, type="primary")
    if have_docs:
        st.button("Clear and start over", on_click=change_documents)

if not have_docs:
    st.stop()

if uploads:
    docs, skipped = cached_load(tuple((f.name, f.getvalue()) for f in uploads))
    source = f"{len(uploads)} uploaded file(s)"
else:
    docs, skipped = cached_sample()
    source = "the sample dataset (BBC news)"

if skipped:
    with st.expander(f"{len(skipped)} file(s) could not be read and were skipped"):
        st.table(pd.DataFrame(skipped, columns=["File", "Reason"]))
if not docs:
    st.error("No readable documents were found. Check the file types and try again.")
    st.stop()

texts = tuple(d["text"] for d in docs)
tokens, index = cached_build(texts, opts)
raw_token_total = sum(len(ir.tokenize(t)) for t in texts)
proc_total = sum(index.doc_len.values())

st.success(f"Loaded **{len(docs)} documents** from {source}. Index is ready, start searching below.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Documents", len(docs))
m2.metric(
    "Tokens after preprocessing", f"{proc_total:,}",
    delta=f"{proc_total - raw_token_total:,} vs raw" if proc_total != raw_token_total else None,
    delta_color="off",
    help="Total terms stored in the index. The grey number is the change caused by preprocessing.",
)
m3.metric("Vocabulary (unique terms)", f"{index.vocab_size:,}")
m4.metric("Avg. tokens per document", f"{proc_total / len(docs):.0f}")
st.write("")

ctx = parts.AppContext(docs=docs, tokens=tokens, index=index, opts=opts, ir=ir)
plugins = parts.discover()

core_tabs = ["Search", "Documents", "Preprocessing", "Inverted index"]
plugin_titles = [getattr(m, "TITLE", name) if m else f"{name} (error)" for name, m, _ in plugins]
all_tabs = st.tabs(core_tabs + plugin_titles)
tab_search, tab_docs, tab_pre, tab_idx = all_tabs[:4]

MODEL_HELP = {
    "TF-IDF ranked": "Ranks documents by **cosine similarity** (lnc.ltc). Rare words that occur often in a "
    "document count most. Best for everyday searching.",
    "Boolean AND": "Returns only documents that contain **every** query term. Precise, may return nothing.",
    "Boolean OR": "Returns documents that contain **any** query term. Broad, sorted by how often the terms occur.",
}

# ----------------------------------------------------------------------------
# Search tab
# ----------------------------------------------------------------------------
with tab_search:
    query = st.text_input(
        "Search query",
        key="query",
        placeholder="Type a query and press Enter, e.g. football match",
        label_visibility="collapsed",
    )
    ex_cols = st.columns([1, 2, 2, 2, 3])
    ex_cols[0].markdown('<span class="hint">Try:</span>', unsafe_allow_html=True)
    for col, q in zip(ex_cols[1:4], ["football match", "mobile phones", "election results"]):
        col.button(q, on_click=set_query, args=(q,), key=f"ex_{q}")

    o1, o2 = st.columns([3, 2])
    model = o1.radio("Retrieval model", list(MODEL_HELP), horizontal=True)
    top_k = o2.slider("Max results to show", 1, 30, 10)
    st.caption(MODEL_HELP[model])

    if not query.strip():
        st.info("Type a query above or click one of the examples to see results.")
    else:
        q_stages = ir.preprocess_trace(query, opts)
        q_terms = q_stages[-1][1]
        if not q_terms:
            st.warning(
                "Nothing is left of this query after preprocessing (it may contain only stop words). "
                "Try other words or turn off stop-word removal in the sidebar."
            )
        else:
            missing = [t for t in dict.fromkeys(q_terms) if t not in index.postings]
            if model == "Boolean AND":
                results = ir.search_boolean(index, q_terms, "AND")
                score_name, fmt = "occurrences", "{:d}"
            elif model == "Boolean OR":
                results = ir.search_boolean(index, q_terms, "OR")
                score_name, fmt = "occurrences", "{:d}"
            else:
                results = ir.search_tfidf(index, q_terms, len(docs))
                score_name, fmt = "cosine", "{:.4f}"

            left, right = st.columns([3, 2], gap="large")
            with left:
                st.subheader(f"{len(results)} document(s) found")
                if missing:
                    st.caption("Not in any document: " + ", ".join(f"`{t}`" for t in missing))
                if not results:
                    tip = "Try **Boolean OR** or **TF-IDF**, which do not need every word." \
                        if model == "Boolean AND" else "Try different words or change the preprocessing."
                    st.info(f"No document matches this query. {tip}")
                else:
                    view = st.segmented_control(
                        "View", ["Cards", "Table"], default="Cards", label_visibility="collapsed"
                    ) or "Cards"
                    shown = results[:top_k]
                    if len(results) > top_k:
                        st.caption(f"Showing the top {top_k}. Use the slider to see more.")
                    if view == "Table":
                        st.dataframe(
                            pd.DataFrame(
                                {
                                    "Rank": range(1, len(shown) + 1),
                                    "Document": [docs[d]["name"] for d, _ in shown],
                                    "Type": [docs[d]["type"] for d, _ in shown],
                                    score_name.title(): [round(s, 4) if isinstance(s, float) else s for _, s in shown],
                                }
                            ),
                            hide_index=True,
                        )
                    else:
                        for rank, (d, s) in enumerate(shown, 1):
                            st.markdown(
                                f'<div class="result-card"><div class="result-head">'
                                f'<span class="result-title">{rank}. {esc(docs[d]["name"])}'
                                f'<span class="badge">{esc(docs[d]["type"])}</span></span>'
                                f'<span class="score">{score_name}: {fmt.format(s)}</span></div>'
                                f'<div class="snippet">{snippet_html(docs[d]["text"], q_terms)}</div></div>',
                                unsafe_allow_html=True,
                            )
                            with st.expander("Open full document"):
                                st.text(docs[d]["text"])

            with right:
                st.subheader("How it was found")
                st.markdown("**1. Your query after each preprocessing step**")
                for name, toks in q_stages:
                    st.markdown(
                        f'<div class="hint">{esc(name)}</div>{chips(toks)}', unsafe_allow_html=True
                    )
                st.write("")
                st.markdown("**2. Postings lists looked up in the index**")
                st.dataframe(
                    pd.DataFrame(
                        [
                            (
                                t,
                                index.df(t),
                                round(index.idf(t), 3),
                                ", ".join(docs[d]["name"] for d in sorted(index.postings.get(t, {}))[:5])
                                + (" …" if index.df(t) > 5 else ""),
                            )
                            for t in dict.fromkeys(q_terms)
                        ],
                        columns=["Term", "df", "idf", "Documents (first 5)"],
                    ),
                    hide_index=True,
                )
                st.caption(
                    "df = number of documents containing the term. idf = log10(N/df): "
                    "the rarer the term, the higher its weight in TF-IDF."
                )
                st.markdown("**3. Combine**")
                st.caption(
                    {
                        "Boolean AND": "Intersect the postings lists (documents in all lists).",
                        "Boolean OR": "Union of the postings lists (documents in any list).",
                        "TF-IDF ranked": "Score every document in the lists by cosine similarity, sort high to low.",
                    }[model]
                )

# ----------------------------------------------------------------------------
# Documents tab
# ----------------------------------------------------------------------------
with tab_docs:
    st.caption("Everything that was read from your upload. Spreadsheet rows appear as separate documents.")
    summary = pd.DataFrame(
        {
            "Document": [d["name"] for d in docs],
            "Type": [d["type"] for d in docs],
            "Words": [len(d["text"].split()) for d in docs],
            "Characters": [len(d["text"]) for d in docs],
        }
    )
    left, right = st.columns([2, 1], gap="large")
    with left:
        f1, f2 = st.columns([2, 3])
        types = sorted(summary["Type"].unique())
        chosen = f1.multiselect("File type", types, default=types)
        name_q = f2.text_input("Filter by name", placeholder="e.g. sport")
        view_df = summary[summary["Type"].isin(chosen)]
        if name_q:
            view_df = view_df[view_df["Document"].str.contains(name_q, case=False, regex=False)]
        st.dataframe(view_df, hide_index=True, height=320)
        st.caption(f"{len(view_df)} of {len(summary)} documents shown")
    with right:
        st.markdown("**Documents per file type**")
        st.bar_chart(summary["Type"].value_counts(), horizontal=True, height=220, color="#4F46E5")
        st.markdown("**Length (words)**")
        st.write(
            f"Shortest {summary['Words'].min():,} · median {int(summary['Words'].median()):,} · "
            f"longest {summary['Words'].max():,}"
        )

    st.subheader("Read a document")
    pick = st.selectbox("Choose a document", [d["name"] for d in docs], key="view_doc")
    doc = next(d for d in docs if d["name"] == pick)
    st.caption(f"Type: {doc['type'].upper()} · {len(doc['text'].split()):,} words")
    st.text_area("Content", doc["text"], height=320, label_visibility="collapsed")

# ----------------------------------------------------------------------------
# Preprocessing tab
# ----------------------------------------------------------------------------
STAGE_HELP = {
    "Tokenization": "Text is cut into words (letters/digits, hyphenated words kept together for now).",
    "Lowercasing": "Every token is lower-cased. Highlighted tokens changed.",
    "Hyphen": "Hyphenated words are handled as chosen in the sidebar. Highlighted tokens changed.",
    "Stop-word": "Common words are dropped. Crossed-out tokens were removed.",
    "Stemming": "Suffixes are cut by the Porter algorithm. Highlighted tokens changed.",
    "Lemmatization": "Words are mapped to their dictionary form. Highlighted tokens changed.",
}


def stage_help(name):
    return next((v for k, v in STAGE_HELP.items() if k in name), "")


def diff_chips(prev, cur, name, limit=60):
    """Show tokens of a stage, marking what this step changed or removed."""
    if prev is None:
        return chips(cur, limit)
    if "Stop-word" in name:
        kept = set(cur)
        return "".join(
            f'<span class="chip {"" if t in kept else "gone"}">{esc(t)}</span>' for t in prev[:limit]
        )
    if len(prev) == len(cur):
        return "".join(
            f'<span class="chip {"changed" if a != b else ""}">{esc(b)}</span>'
            for a, b in zip(prev[:limit], cur[:limit])
        )
    changed = set(cur) - set(prev)
    return "".join(
        f'<span class="chip {"changed" if t in changed else ""}">{esc(t)}</span>' for t in cur[:limit]
    )


with tab_pre:
    st.caption(
        "See exactly what each preprocessing step does. Steps follow the sidebar settings; "
        "turn one off there and it disappears here."
    )
    src = st.radio("Text to inspect", ["A document", "My own sentence"], horizontal=True)
    if src == "A document":
        pick2 = st.selectbox("Choose a document", [d["name"] for d in docs], key="pre_doc")
        text = next(d["text"] for d in docs if d["name"] == pick2)
        with st.expander("Raw text (first 600 characters)"):
            st.text(text[:600])
    else:
        text = st.text_area(
            "Type any text",
            "The long-term Elections were running smoothly, said the U.K.'s e-mail providers.",
            height=90,
        )

    stages = ir.preprocess_trace(text, opts)
    st.dataframe(
        pd.DataFrame(
            {
                "Step": [s for s, _ in stages],
                "Tokens": [len(t) for _, t in stages],
                "Unique tokens": [len(set(t)) for _, t in stages],
                "Change": ["-"] + [
                    f"{len(stages[i][1]) - len(stages[i - 1][1]):+d} tokens, "
                    f"{len(set(stages[i][1])) - len(set(stages[i - 1][1])):+d} unique"
                    for i in range(1, len(stages))
                ],
            }
        ),
        hide_index=True,
    )
    st.markdown(
        '<span class="chip changed">changed</span> <span class="chip gone">removed</span> '
        '<span class="hint">(first 60 tokens shown per step)</span>',
        unsafe_allow_html=True,
    )
    prev = None
    for name, toks in stages:
        with st.expander(f"{name}  ·  {len(toks)} tokens", expanded=True):
            st.caption(stage_help(name))
            st.markdown(diff_chips(prev, toks, name), unsafe_allow_html=True)
        prev = toks

    raw_hy = [t for t in ir.tokenize(text) if "-" in t]
    if raw_hy:
        st.markdown("**Hyphenated words in this text and how they end up**")
        uniq = list(dict.fromkeys(raw_hy))[:15]
        st.dataframe(
            pd.DataFrame(
                {
                    "Original": uniq,
                    f"After full pipeline (hyphens: {hyphen})": [
                        " | ".join(ir.preprocess(t, opts)) or "(removed)" for t in uniq
                    ],
                }
            ),
            hide_index=True,
        )

# ----------------------------------------------------------------------------
# Inverted index tab
# ----------------------------------------------------------------------------
with tab_idx:
    st.caption(
        f"The inverted index maps each term to its **postings list**: the documents that contain it and "
        f"how often (term frequency). Built from {len(docs)} documents with the current sidebar settings."
    )
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown("**Browse the index**")
        b1, b2 = st.columns([3, 2])
        prefix = b1.text_input("Show terms starting with", placeholder="e.g. elect", key="idx_prefix")
        order = b2.selectbox("Sort by", ["Document frequency", "Alphabetical"], key="idx_sort")
        rows = [
            (
                t,
                len(p),
                sum(p.values()),
                "; ".join(f"{docs[d]['name']}:{tf}" for d, tf in sorted(p.items())[:4])
                + (" …" if len(p) > 4 else ""),
            )
            for t, p in index.postings.items()
            if not prefix or t.startswith(prefix.strip().lower() if lowercase else prefix.strip())
        ]
        idx_df = pd.DataFrame(rows, columns=["Term", "df", "Total freq", "Postings (document:tf)"])
        if order == "Alphabetical":
            idx_df = idx_df.sort_values("Term")
        else:
            idx_df = idx_df.sort_values(["df", "Total freq", "Term"], ascending=[False, False, True])
        st.dataframe(idx_df.head(500), hide_index=True, height=420)
        st.caption(f"{len(idx_df):,} matching terms (first 500 shown)")
        full = pd.DataFrame(
            [(t, docs[d]["name"], tf) for t, p in sorted(index.postings.items()) for d, tf in sorted(p.items())],
            columns=["term", "document", "tf"],
        )
        st.download_button(
            "Download full index (CSV)", full.to_csv(index=False).encode(), "inverted_index.csv", "text/csv"
        )
    with c2:
        st.markdown("**Look up a word**")
        word = st.text_input(
            "Type a word in normal form, it is preprocessed for you", placeholder="e.g. elections", key="idx_word"
        )
        if word.strip():
            terms = ir.preprocess(word, opts)
            if not terms:
                st.warning("This word is removed by preprocessing (probably a stop word).")
            for t in dict.fromkeys(terms):
                st.markdown(f"`{esc(word.strip())}` → index term **`{esc(t)}`**")
                plist = index.postings.get(t)
                if plist:
                    st.caption(f"Found in {len(plist)} document(s), idf = {index.idf(t):.3f}")
                    st.dataframe(
                        pd.DataFrame(
                            [(docs[d]["name"], tf) for d, tf in sorted(plist.items(), key=lambda x: -x[1])],
                            columns=["Document", "Term frequency"],
                        ),
                        hide_index=True,
                    )
                else:
                    st.warning("Not in the index.")

# ----------------------------------------------------------------------------
# Plug-in tabs from the other parts (parts/part_*.py)
# ----------------------------------------------------------------------------
for tab, (name, mod, err) in zip(all_tabs[4:], plugins):
    with tab:
        if err:
            st.error(f"`parts/{name}.py` could not be loaded:")
            st.code(err)
            continue
        try:
            mod.render(ctx)
        except Exception as exc:  # one broken part must not break the whole app
            st.error(f"This tab hit an error: {type(exc).__name__}: {exc}")
            st.exception(exc)
