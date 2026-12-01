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
dataset/                    60 BBC sample articles in mixed file formats
experiments/
  run_preprocessing_experiment.py      Preprocessing experiment script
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
| D. BST vs B-Tree dictionary search | **Next task — not implemented yet** | Create a new plugin, e.g. `parts/part_d_tree_comparison.py` |
| E. Tolerant retrieval | Pending | Implement after Part D; see next teammate hand-off below |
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

## What the next teammate should do

**Continue with Part D. Do not rewrite or replace Part A, B or C.** The app already has a plugin architecture: adding a file named `parts/part_d_*.py` makes it appear as another tab. The shared context is passed to `render(ctx)`.

### Part D — Dictionary Search using BST and B-Tree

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

### Part E — Tolerant Retrieval (after Part D)

The assignment permits one or more of these approaches:

- Wildcard queries.
- Spelling correction.
- Edit-distance correction.
- K-gram index.
- Phonetic correction.

Choose an approach that can be demonstrated clearly through the Streamlit front end. Show an imperfect query, the suggested/corrected or expanded terms, and the retrieved documents. Explain the method's behaviour and limitations. Coordinate with the team before adding another plugin so the implementation does not duplicate someone else's work.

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
