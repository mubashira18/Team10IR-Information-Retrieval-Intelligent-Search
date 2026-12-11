# Information Retrieval System - Group 10

A Streamlit web app for exploring an end-to-end Information Retrieval (IR) workflow: upload a document collection, preprocess text, build indexes, search documents, and inspect intermediate and final results.

## Contents

1. [Installation](#installation)
2. [Run the app](#run-the-app)
3. [Project structure](#project-structure)
4. [How to use the app](#how-to-use-the-app)
5. [Assignment parts in the app](#assignment-parts-in-the-app)
6. [Running in the BITS Virtual Lab](#running-in-the-bits-virtual-lab)
7. [Tests](#tests)
8. [Dataset](#dataset)
9. [Report](#report)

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
README.md                               Setup and usage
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

## Assignment parts in the app

| Part | Tab | What it shows |
|---|---|---|
| A. Streamlit end-to-end workflow | Search, Documents, Preprocessing, Inverted index | Upload or sample dataset, document viewer, search (TF-IDF, Boolean AND/OR), tokens after each preprocessing step, inverted index |
| B. Text preprocessing | Preprocessing tab and **Part B - Stemming vs Lemmatization** | Effect of each step; 15-query comparison of no normalisation, Porter stemming and WordNet lemmatization (P@5, P@10, MAP) with an inference |
| C. Phrase queries | **Part C - Phrase Queries** | Biword and positional index representations, results for a phrase, biword false positives (try `best rock act`), inference |
| D. BST vs B-Tree | **Part D - BST vs B-Tree** | Tree structure, term lookup, prefix search, search and retrieval timing over 13 queries, full-vocabulary benchmark, inference |
| E. Tolerant retrieval | **Part E - Tolerant Retrieval** | Wildcards with a k-gram index, spelling correction by edit distance, Soundex, and an evaluation on 37 labelled queries |

All parts use the documents and sidebar preprocessing settings loaded in the app. Relevance in Part B is approximated by the BBC category in each filename (not human judgements).

## Running in the BITS Virtual Lab

The lab provides JupyterLab with a terminal. We exposed the app with a Cloudflare quick tunnel:

```bash
cd /workspace/Team10IR-Information-Retrieval-Intelligent-Search
pip install -r requirements.txt
streamlit run app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
# in a second terminal
./cloudflared tunnel --url http://localhost:8501
```

Open the `https://...trycloudflare.com` address that cloudflared prints.

## Tests

```bash
python -m unittest tests.test_part_d tests.test_part_e -v
```

`experiments/` holds scripts that print the Part B and Part E result tables from the command line.

## Dataset

The sample collection contains 60 BBC news articles across five categories: business, entertainment, politics, sport and tech. It includes mixed document formats for demonstrating file loading. The source text is already lower-case and has apostrophes removed. The articles are used for coursework; respect the source dataset's copyright and licence terms.

## Report

The group report (implementation, Virtual Lab screenshots, experimental results, tables and inferences) is `Group10_IR_Assignment1_Report.pdf`.
