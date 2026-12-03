# Information Retrieval System - Group 10

A Streamlit web app for exploring an end-to-end Information Retrieval (IR) workflow: upload a document collection, preprocess text, build indexes, search documents, and inspect intermediate and final results.

## Contents

1. [Installation](#installation)
2. [Run the app](#run-the-app)
3. [Project structure](#project-structure)
4. [How to use the app](#how-to-use-the-app)
5. [Assignment progress and where to find each part](#assignment-progress-and-where-to-find-each-part)
6. [What the next teammate should do](#what-the-next-teammate-should-do)
7. [Dataset](#dataset)
8. [Adding a new part](#adding-a-new-part)

## Installation

1. Install Python 3.9 or newer.
2. Open a terminal in this folder (the one containing `app.py`).
3. Optionally create and activate a virtual environment:

   ```bash
   python -m venv venv
   # Windows
   venv\\Scripts\\activate
   # macOS / Linux
   source venv/bin/activate
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

This installs Streamlit, pandas, pypdf, python-docx, openpyxl and nltk.

Lemmatization uses NLTK WordNet data bundled in `nltk_data/`; no additional download should be needed.

## Run the app

From the project root:

```bash
streamlit run app.py
```

If the `streamlit` command is not recognised on Windows:

```bash
python -m streamlit run app.py
```

The app normally opens at http://localhost:8501.

## Project structure

```
app.py                      Streamlit front end (run this)
ir_core.py                  Shared backend: file loading, preprocessing, inverted index, retrieval
parts/
  __init__.py               Discovers part_*.py plugins and passes them a shared AppContext
  _template.py              Starter template for a new assignment part
  part_b_preprocessing_comparison.py  Part B: stemming vs lemmatization experiment
  part_c_phrase_queries.py             Part C: biword and positional phrase search
  part_d_bst_btree.py                  Part D: BST vs B-Tree dictionary search (UI)
  dict_trees.py                        Part D: BST and B-Tree implementations
  part_e_tolerant_retrieval.py         Part E: tolerant retrieval (UI)
  tolerant_retrieval.py                Part E: k-gram index, wildcards, edit distance, Soundex
dataset/                    60 BBC sample articles in mixed file formats
experiments/
  run_preprocessing_experiment.py      Preprocessing experiment script
  run_tolerant_experiment.py           Part E evaluation tables (Markdown, for the report)
tests/
  test_part_d.py                       Part D automated tests (unit + end-to-end)
  test_part_e.py                       Part E automated tests (unit + dataset + end-to-end)
nltk_data/corpora/wordnet.zip           Offline WordNet data
.streamlit/config.toml                  Streamlit theme
requirements.txt                        Python dependencies
README.md                               Setup, usage and teammate hand-off notes
```

## How to use the app

1. **Add documents.** Upload files (txt, pdf, docx, xlsx, csv, or a zip containing supported files), or choose **Use the sample dataset**. Each row of an Excel/CSV file becomes one document.
2. **Choose preprocessing in the sidebar.** The settings apply to the documents and queries:
   - Lowercasing: makes terms such as `Apple` and `apple` equivalent.
   - Hyphen handling: split, merge, or keep hyphenated words.
   - Stop-word removal: removes common words such as `the`, `is`, and `of`.
   - Word normalisation: none, stemming, or lemmatization.
3. **Search tab.** Enter a query and choose TF-IDF ranked retrieval, Boolean AND, or Boolean OR. Inspect result documents and the explanation of how the query was processed.
4. **Documents tab.** Browse loaded documents and inspect their full text.
5. **Preprocessing tab.** Inspect the tokens produced at each preprocessing stage.
6. **Inverted index tab.** Browse terms and postings lists, and look up a term.

Changing a sidebar preprocessing option rebuilds the shared document tokens and inverted index. Parts B and C use the same loaded collection and current preprocessing settings where described below.

## Assignment progress and where to find each part

| Assignment part | Status | Where / how to check |
|---|---|---|
| A. Streamlit end-to-end workflow and core retrieval | Existing implementation | Main app: upload, Documents, Search, Preprocessing and Inverted index tabs |
| B. Stemming vs lemmatization | Implemented and merged; run and verify experiment before final report | **Part B - Stemming vs Lemmatization** tab |
| C. Biword and positional phrase queries | Implemented and merged; test with sample phrases and record screenshots | **Part C - Phrase Queries** tab |
| D. BST vs B-Tree dictionary search | Implemented; run the tests and record timings before the final report | **Part D - BST vs B-Tree** tab; tests: `python -m unittest tests.test_part_d -v` |
| E. Tolerant retrieval | Implemented; run the evaluation and record screenshots before the final report | **Part E - Tolerant Retrieval** tab; tests: `python -m unittest tests.test_part_e -v` |
| G. Inference and discussion | Pending final report work | Record evidence and conclusions for every assignment part |

### Part B — Stemming vs Lemmatization

Open the **Part B - Stemming vs Lemmatization** tab and click **Run preprocessing comparison**.

- The experiment evaluates the same 15 queries across the five BBC categories (business, entertainment, politics, sport and tech).
- It compares no normalisation, Porter stemming and WordNet lemmatization.
- Lowercasing, hyphen handling and stop-word settings are held constant at the current sidebar selections; only the normalisation method changes.
- The results include vocabulary size, indexed token count, mean P@5, mean P@10 and MAP, plus per-query results.
- The app uses the BBC category in each filename as a simple relevance label. This is a reproducible proxy, **not human relevance judgements**. Explain this limitation in the report.
- Use the measured output from your own run in the report; do not copy or invent metric values.

### Part C — Biword Index vs Positional Index

Open the **Part C - Phrase Queries** tab.

- The tab displays a sample of the biword index and positional index built from the shared preprocessed document tokens.
- Enter a phrase containing at least two processed terms.
- The comparison displays biword candidate documents, exact positional matches and any biword false positives.
- A two-word phrase is represented by one biword, so the two methods should agree for that phrase. For phrases of three or more terms, biword candidates can include false positives because the adjacent pairs can occur at different locations in a document.
- The positional index checks exact consecutive token offsets and therefore verifies the complete phrase.
- The index-size counts are collection-level values and should not change just because the search phrase changes. The candidate/match counts should update for each new phrase.
- Both indexes and the query use the current sidebar preprocessing settings. Positions are zero-based offsets in the preprocessed token sequence.

For evidence, try a phrase that appears in the sample collection and another phrase that does not. If possible, also demonstrate a multiword query that produces a biword false positive. Record actual results and screenshots.

### Part D — Dictionary Search using BST and B-Tree

Open the **Part D - BST vs B-Tree** tab. The tree code is in `parts/dict_trees.py` (plain Python, no Streamlit); the tab is `parts/part_d_bst_btree.py`.

- Both trees are built from the same unique vocabulary: the terms of the shared inverted index under the current sidebar settings. Each tree maps a term to its postings list.
- **Insertion order** (alphabetical, random, or order of first appearance in the documents) and the **B-Tree minimum degree t** (each node holds t-1 to 2t-1 keys) are configurable.
- Section 1 shows tree height, node count and build time. Section 2 looks up one term and shows comparisons, nodes visited and the search path. Section 3 is a prefix (wildcard) search, e.g. `elect*`.
- Section 4 is the **query timing experiment** required by the assignment. For each query term it measures **search time** (finding the term in the tree) and **retrieval time** (turning the found postings into a ranked list of document names) for both trees. Each figure is the median of 5 rounds of repeated calls. Tree build time is excluded. A **Results match** column checks that both trees return the same postings.
- Section 5 benchmarks every vocabulary term under every insertion order, and shows the effect of t.
- Both inference boxes are generated from the measured numbers, so they change with the settings.

What to expect: with **alphabetical** insertion the BST degenerates into a linked list (height = vocabulary size), and the B-Tree is far faster. With **random** insertion the BST is reasonably balanced and can be *faster* than the B-Tree in Python, even with more comparisons, because each B-Tree step also searches inside a node. Retrieval time is the same for both, since both trees point to the same postings list. Use the measured output from your own run in the report; do not copy or invent timing values.

#### Testing Part D

1. Automated tests (unit, real-dataset and headless end-to-end app tests):
   ```
   python -m unittest tests.test_part_d -v
   ```
   All 14 tests should report `ok`.
2. Manual end-to-end check: run `streamlit run app.py`, choose **Use the sample dataset**, open the **Part D - BST vs B-Tree** tab, then:
   - Section 1, alphabetical order: BST height equals the vocabulary size, and the B-Tree height is small (about 7 for t=3).
   - Section 2: look up `election`. Both trees find it with the same documents, and the BST uses far more comparisons.
   - Section 3: prefix `elect`. Both trees list the same matching terms.
   - Section 4: every **Results match** value is True, missing terms (`zebra`, `xyzzy`) show Found = False with retrieval time 0, and the inference names the faster structure.
   - Switch the insertion order to **Random shuffle** and watch the BST timings drop. Move the **t** slider and watch the B-Tree height and node visits change.
   - Change a sidebar preprocessing option (e.g. stemming). The vocabulary size and query terms update, with no errors.
3. For the report, record screenshots of sections 1, 4 and 5 for at least the alphabetical and random orders, and note the vocabulary size, t and repetitions shown in the caption under the timing table.

### Part E — Tolerant Retrieval

Open the **Part E - Tolerant Retrieval** tab. The algorithms are in `parts/tolerant_retrieval.py` (plain Python, no Streamlit); the tab is `parts/part_e_tolerant_retrieval.py`. Everything follows IIR chapter 3 / lecture L4.

- **Which vocabulary.** The k-gram and Soundex indexes are built over the *surface* words of the collection: lowercased, with the sidebar's hyphen and stop-word settings, but **not stemmed or lemmatized**. Wildcards and corrections must return real words (with stemming on, `retrieval` is indexed as `retriev`, so `ret*val` could never match it). Each word found is then preprocessed with the sidebar settings and looked up in the shared inverted index, so the documents agree with the Search tab.
- **Controls:** k (2, 3 or 4), Jaccard threshold, maximum edit distance, and whether a transposition counts as one edit (Damerau variant).
- Section 1 **Tolerant search**: each query word is a wildcard (`*`), an exact word, or corrected (edit distance or Soundex). Expansions of a word are ORed, words are ANDed. The caption shows how many documents plain Boolean AND finds for the same query.
- Section 2 **Wildcard**: the k-grams that are ANDed, their postings sizes, candidates, the **false positives removed by the post-filter**, matches and documents. Try `pr*s*nt` or `s*ate` (false positives) and `c*mp*r` (pieces shorter than k, so the whole vocabulary is scanned; switch to k=2).
- Section 3 **Spelling correction**: query k-grams, every candidate with shared k-grams, Jaccard, edit distance, df and why it was kept or dropped, the Levenshtein matrix for a chosen candidate, and a brute-force comparison (edit distance to every term).
- Section 4 **Soundex**: step-by-step codes for the IIR/lecture algorithm and American Soundex (they differ, e.g. *Skill* = S240 vs S400) and the vocabulary words sharing the code.
- Section 5 **Evaluation**: click **Run evaluation**. 37 labelled queries (28 spelling/name, 9 wildcard) are run through k-gram + edit distance, brute-force edit distance and Soundex, with top-1 / top-5 accuracy, candidates and median time, plus a k × Jaccard-threshold sweep. The inference is generated from the measured numbers.
- The same tables can be printed for the report with `python experiments/run_tolerant_experiment.py` (add `--transpositions` for the Damerau variant). The labelled queries are for the sample dataset; with other documents, queries whose intended word is missing are skipped and listed.

What to expect with the defaults (k=3, Jaccard 0.3, max edit 2): k-gram filtering computes about 2 edit distances per query instead of ~4,700 and is a few hundred times faster than brute force, but misses some short words and transpositions that brute force finds; Soundex finds names typed by sound but fails when the first letter is wrong. Use the numbers from your own run in the report.

## What the next teammate should do

**Parts A–E are implemented. Do not rewrite or replace them.** Remaining work: run every tab in the BITS Virtual Lab, take screenshots, and write the Part G inferences into the report (see the checklist below). The app has a plugin architecture: a file named `parts/part_<letter>_*.py` appears as another tab, and the shared context is passed to `render(ctx)`.

### Part D — Dictionary Search using BST and B-Tree (done, kept for reference)

Assignment requirements:

1. Build a dictionary of unique terms from the document collection (reuse the shared preprocessed tokens or vocabulary; do not create a separate, inconsistent corpus).
2. Implement a Binary Search Tree (BST).
3. Implement a B-Tree.
4. Compare both structures using:
   - Query search time.
   - Retrieval time for the documents associated with a found term.
5. Run multiple queries and show the measured results in a Streamlit table.
6. Add an inference based on the actual experiment: discuss which structure was faster for this dataset and workload.

Suggested implementation plan:

- Create `parts/part_d_tree_comparison.py` and define a unique `TITLE`.
- Implement the tree data structures and their insert/search operations in plain Python functions or classes.
- Build both trees from the exact same unique vocabulary.
- Use the same set of query terms for both structures and verify that both return the same search result.
- Measure repeated searches with `time.perf_counter()`; report a stable statistic such as the average over multiple repetitions. Keep tree construction time separate from query search time.
- For retrieval time, use the matched term's postings from the shared inverted index to obtain document IDs / document names. Measure the same retrieval operation for both methods and explain what is being timed.
- Show query-level timings and an overall comparison in the Streamlit tab. Include the number of vocabulary terms, B-Tree order/minimum degree, number of queries and repetitions so the experiment is reproducible.
- Avoid claiming that one tree is always faster based on a single query. The result depends on tree balancing, B-Tree order, data size and measurement noise.

Use `parts/_template.py` as the starting point. Check the existing `AppContext` in `parts/__init__.py` before using shared data. Do not edit `app.py` or `ir_core.py` unless there is a demonstrated need.

### Final report and evidence checklist

Before submission, the team should:

- Run the full app with the sample dataset and test every tab.
- Capture screenshots from the running app (including the B, C, D and E experiments).
- Record actual experimental tables and observations; do not invent timing or retrieval metrics.
- Write an inference for each required task and discuss limitations and possible improvements.
- Verify the app and dependencies in the BITS Virtual Lab, as required by the assignment.
- Include installation and run instructions in this README.

## Adding a new part

1. Copy `parts/_template.py` to a new filename matching `parts/part_<letter>_<topic>.py`, for example `parts/part_d_tree_comparison.py`.
2. Give the module a unique `TITLE` and implement `render(ctx)`.
3. Use the shared `ctx` rather than loading the dataset again:
   - `ctx.docs`: loaded document records (each has `name`, `type`, `text`).
   - `ctx.tokens`: current preprocessed tokens, keyed by document ID.
   - `ctx.index`: shared inverted index.
   - `ctx.opts`: current preprocessing options.
   - `ctx.ir`: the `ir_core` module.
   - `ctx.preprocess(text)`: preprocess a query with the current sidebar options.
4. Give every Streamlit widget a unique key.
5. Include an inference in the UI, as the assignment requires.
6. Run `streamlit run app.py` and test the new tab with the sample dataset.

## Dataset

The sample collection contains 60 BBC news articles across five categories: business, entertainment, politics, sport and tech. It includes mixed document formats for demonstrating file loading. The source text is already lower-case and has apostrophes removed. The articles are used for coursework; respect the source dataset's copyright and licence terms.
