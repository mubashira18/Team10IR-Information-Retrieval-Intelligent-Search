# Information retrieval system - Group 10


A Streamlit web app where you upload a document collection, choose preprocessing steps,
search it, and see every step in between (tokens, inverted index, postings lists, scores).
Everything runs from the browser.

## Contents
1. [Steps to install dependencies](#steps-to-install-dependencies)
2. [Command to run the app](#command-to-run-the-app)
3. [Project structure](#project-structure)
4. [How to use the app](#how-to-use-the-app)
5. [Checking each requirement](#checking-each-requirement)
6. [Dataset](#dataset)
7. [Adding your part (teammates)](#adding-your-part-teammates)

## Steps to install dependencies

1. Install Python 3.9 or newer.
2. Open a terminal in this folder (the one containing `app.py`).
3. (Optional) Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate            # Windows
   source venv/bin/activate         # macOS / Linux
   ```
4. Install the dependencies:
   ```
   pip install -r requirements.txt
   ```
   This installs streamlit, pandas, pypdf, python-docx, openpyxl and nltk.

Lemmatization uses NLTK WordNet data, which is already bundled in `nltk_data/`, so no extra
download is needed and the app also works offline (for example on the BITS Virtual Lab).

## Command to run the app

```
streamlit run app.py
```

On Windows, if `streamlit` is not recognised, use:

```
python -m streamlit run app.py
```

The app opens in the browser at http://localhost:8501.

## Project structure

```
app.py                      Streamlit front end (run this)
ir_core.py                  Back end: file loading, preprocessing, inverted index, retrieval
parts/                      One file per teammate's part, each shown as its own tab
  __init__.py               Finds parts/part_*.py and passes them the shared data (AppContext)
  _template.py              Copy this to start a new part
dataset/                    60 BBC news articles (TXT, DOCX, PDF, XLSX)
experiments/
  run_preprocessing_experiment.py   Preprocessing experiment (stemming vs lemmatization numbers)
nltk_data/corpora/wordnet.zip       WordNet data for offline lemmatization
.streamlit/config.toml      Colour theme
requirements.txt            Python dependencies
```

## How to use the app

1. **Add documents.** Upload files (txt, pdf, docx, xlsx, csv, or one .zip of them), or click
   **Use the sample dataset**. Each row of an Excel/CSV file becomes one document. Files that
   cannot be read are listed with the reason.
2. **Choose preprocessing (sidebar).** These settings apply to every document and to every query:
   - *Lowercasing*: "Apple" and "apple" become the same term.
   - *Hyphen handling*: "long-term" is split into "long" + "term", merged into "longterm", or kept.
   - *Remove stop words*: drops very common words such as "the", "is", "of".
   - *Word normalisation*: none, stemming ("elections" -> "elect") or lemmatization
     ("elections" -> "election", "ran" -> "run").
   - *Current pipeline* shows the active steps; *Reset to defaults* restores them.
   Changing a setting rebuilds the index immediately.
3. **Search tab.** Type a query or click an example, choose TF-IDF ranked, Boolean AND or
   Boolean OR, and set how many results to show. Results show highlighted passages and can be
   opened in full. The "How it was found" panel shows the query after each preprocessing step,
   the postings lists used (df, idf), and how they were combined.
4. **Documents tab.** All loaded documents with type and length, filters, a chart by file type,
   and a viewer for the full text.
5. **Preprocessing tab.** Pick a document, or type your own sentence, and see the tokens after
   each step. Changed tokens are highlighted and removed tokens are crossed out.
6. **Inverted index tab.** Browse terms with their postings lists, look up any word (it is
   preprocessed for you), and download the full index as CSV.

## Checking each requirement

| Requirement | Where to check it |
|---|---|
| A. Upload a dataset or document collection | Start screen, "Step 1: Add documents" |
| A. View the uploaded documents | Documents tab |
| A. Enter search queries from the front end | Search tab |
| A. Select preprocessing and retrieval options | Sidebar (preprocessing), Search tab (retrieval model) |
| A. Display intermediate and final outputs | Search tab "How it was found", Preprocessing tab, Inverted index tab |
| B. Tokenization, inverted index creation | Preprocessing tab (step 1), Inverted index tab |
| B. Lowercasing | Preprocessing tab, use "My own sentence" (the dataset is already lower-case) |
| B. Stop-word removal | Preprocessing tab (removed tokens crossed out) |
| B. Hyphen handling | Sidebar option; Preprocessing tab table of hyphenated words |
| B. Stemming and/or lemmatization | Sidebar option; Preprocessing tab last step |
| B. Stemming vs lemmatization comparison | To do (Part B) |
| C. Phrase queries (biword, positional) | To do (Part C) |
| D. BST vs B-Tree dictionary search | To do (Part D) |
| E. Tolerant retrieval | To do (Part E) |

Quick test with the sample dataset:
- Search `football matches won` with TF-IDF: the top four results are sport articles.
- Keep the query and switch the sidebar from None to Lemmatization: the "How it was found" panel
  shows "matches" becoming "match" and "won" becoming "win", and another sport article
  (sport_041) moves into the top three.
- Preprocessing tab, "My own sentence", turn lowercasing and hyphen handling on and off to see
  each step's effect.

## Dataset

60 articles from the BBC News dataset (Greene and Cunningham, ICML 2006), taken from the
Hugging Face copy `SetFit/bbc-news`. A random sample (seed 42, at least 200 words each) of 12
articles per category: business, entertainment, politics, sport, tech. They are stored as
20 TXT, 20 DOCX, 10 PDF and one XLSX file with 10 rows, so 60 documents in total.
The source text is already lower-case and has apostrophes removed.
The articles are copyright of the BBC and are used here for coursework only.
WordNet (in `nltk_data/`) is (c) Princeton University, under the WordNet licence.
