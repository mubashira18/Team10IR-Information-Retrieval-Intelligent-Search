"""
ir_core.py - backend logic for the Streamlit IR system (Assignment 1, Part A).

Contains: document loading (txt/pdf/docx/xlsx/csv/zip), text preprocessing,
inverted index creation and basic retrieval (Boolean + TF-IDF).
The UI lives in app.py. Later parts (phrase queries, trees, tolerant
retrieval) can be added as new functions/modules without changing this file.
"""
import io
import math
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

import os

import pandas as pd

# Use a bundled copy of the NLTK WordNet data (./nltk_data) when present, so
# lemmatization also works on machines without internet access (e.g. a lab VM).
_LOCAL_NLTK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nltk_data")

SUPPORTED_EXT = ("txt", "md", "pdf", "docx", "xlsx", "xls", "csv")

# --------------------------------------------------------------------------
# 1. Document loading
# --------------------------------------------------------------------------


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="ignore")


def _read_pdf(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _read_docx(data: bytes) -> str:
    from docx import Document

    doc = Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:
        for row in table.rows:
            parts.append(" ".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def _read_table(name: str, data: bytes, ext: str):
    """Spreadsheet/CSV: every row becomes one document."""
    if ext == "csv":
        frames = {"": pd.read_csv(io.BytesIO(data))}
    else:
        frames = pd.read_excel(io.BytesIO(data), sheet_name=None)
    docs = []
    for sheet, df in frames.items():
        cols = list(df.columns)
        lower = {str(c).lower(): c for c in cols}
        id_col = next((lower[k] for k in ("doc_id", "id", "name", "title") if k in lower), None)
        text_cols = [lower[k] for k in ("text", "content", "body", "article") if k in lower]
        if not text_cols:
            text_cols = [c for c in cols if c != id_col]
        for i, row in df.iterrows():
            text = "\n".join(str(row[c]) for c in text_cols if pd.notna(row[c]))
            if not text.strip():
                continue
            row_id = str(row[id_col]) if id_col is not None else f"row{i + 1}"
            label = f"{name} [{row_id}]" if not sheet else f"{name} [{sheet}:{row_id}]"
            docs.append({"name": label, "type": ext, "text": text})
    return docs


def _load_one(name: str, data: bytes):
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext in ("txt", "md"):
        return [{"name": name, "type": ext, "text": _decode(data)}]
    if ext == "pdf":
        return [{"name": name, "type": ext, "text": _read_pdf(data)}]
    if ext == "docx":
        return [{"name": name, "type": ext, "text": _read_docx(data)}]
    if ext in ("xlsx", "xls", "csv"):
        return _read_table(name, data, ext)
    return []


def load_documents(files):
    """files: list of (filename, bytes). ZIP archives are expanded.
    Returns (docs, skipped) where docs = list of dicts(name, type, text)."""
    docs, skipped = [], []

    def handle(name, data):
        try:
            got = _load_one(name, data)
        except Exception as exc:  # corrupt file etc.
            skipped.append((name, f"{type(exc).__name__}: {exc}"))
            return
        if not got:
            skipped.append((name, "unsupported or empty file"))
        for d in got:
            if d["text"].strip():
                docs.append(d)
            else:
                skipped.append((d["name"], "no extractable text"))

    for fname, data in files:
        if fname.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for info in zf.infolist():
                    base = info.filename.rsplit("/", 1)[-1]
                    if info.is_dir() or info.filename.startswith("__MACOSX") or base.startswith("."):
                        continue
                    handle(base, zf.read(info))
        else:
            handle(fname, data)

    # make names unique
    seen = Counter()
    for d in docs:
        seen[d["name"]] += 1
        if seen[d["name"]] > 1:
            d["name"] = f"{d['name']} ({seen[d['name']]})"
    docs.sort(key=lambda d: d["name"])
    return docs, skipped


# --------------------------------------------------------------------------
# 2. Preprocessing
# --------------------------------------------------------------------------

STOPWORDS = frozenset("""
a about above after again against all am an and any are aren as at be because been before being below
between both but by can cannot could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me more most my
myself no nor not of off on once only or other our ours ourselves out over own same she should so some
such than that the their theirs them themselves then there these they this those through to too under
until up very was we were what when where which while who whom why will with would you your yours
yourself yourselves also may might must shall us s t d ll m re ve
""".split())

TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")


@dataclass(frozen=True)
class PreprocOptions:
    lowercase: bool = True
    hyphen: str = "split"        # "split" | "merge" | "keep"
    stopwords: bool = True
    normalize: str = "none"      # "none" | "stem" | "lemma"


@lru_cache(maxsize=None)
def _stemmer():
    from nltk.stem import PorterStemmer

    return PorterStemmer()


@lru_cache(maxsize=None)
def _lemmatizer():
    """WordNet lemmatizer; downloads wordnet on first use. None if unavailable."""
    import nltk
    from nltk.stem import WordNetLemmatizer

    if os.path.isdir(_LOCAL_NLTK) and _LOCAL_NLTK not in nltk.data.path:
        nltk.data.path.insert(0, _LOCAL_NLTK)
    lem = WordNetLemmatizer()
    try:
        lem.lemmatize("tests")
        return lem
    except LookupError:
        try:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
            lem.lemmatize("tests")
            return lem
        except Exception:
            return None


def load_folder(path):
    """Load every supported file in a folder (used for the bundled sample dataset)."""
    files = []
    for name in sorted(os.listdir(path)):
        full = os.path.join(path, name)
        if os.path.isfile(full) and not name.startswith("."):
            with open(full, "rb") as fh:
                files.append((name, fh.read()))
    return load_documents(files)


def lemmatizer_available() -> bool:
    return _lemmatizer() is not None


@lru_cache(maxsize=None)
def _stem(word: str) -> str:
    return _stemmer().stem(word)


@lru_cache(maxsize=None)
def _lemma(word: str) -> str:
    lem = _lemmatizer()
    if lem is None:
        return word
    out = lem.lemmatize(word, "v")
    return out if out != word else lem.lemmatize(word, "n")


def tokenize(text: str):
    text = text.replace("\u2011", "-")             # non-breaking hyphen
    text = re.sub(r"['\u2019]", "", text)           # don't -> dont (avoids stray "t", "s")
    return TOKEN_RE.findall(text)


def preprocess_trace(text: str, opts: PreprocOptions):
    """Return a list of (stage_name, tokens) showing the effect of each step."""
    stages = []
    toks = tokenize(text)
    stages.append(("1. Tokenization", toks))
    if opts.lowercase:
        toks = [t.lower() for t in toks]
        stages.append(("2. Lowercasing", toks))
    if opts.hyphen == "split":
        toks = [p for t in toks for p in t.split("-") if p]
        stages.append(("3. Hyphen handling (split)", toks))
    elif opts.hyphen == "merge":
        toks = [t.replace("-", "") for t in toks]
        stages.append(("3. Hyphen handling (merge)", toks))
    if opts.stopwords:
        toks = [t for t in toks if t.lower() not in STOPWORDS]
        stages.append(("4. Stop-word removal", toks))
    if opts.normalize == "stem":
        toks = [_stem(t) for t in toks]
        stages.append(("5. Stemming (Porter)", toks))
    elif opts.normalize == "lemma":
        toks = [_lemma(t) for t in toks]
        stages.append(("5. Lemmatization (WordNet)", toks))
    return stages


def preprocess(text: str, opts: PreprocOptions):
    return preprocess_trace(text, opts)[-1][1]


# --------------------------------------------------------------------------
# 3. Inverted index and retrieval
# --------------------------------------------------------------------------


class InvertedIndex:
    """term -> {doc_id: term frequency}"""

    def __init__(self, doc_tokens):
        self.postings = defaultdict(dict)
        self.doc_len = {}
        for doc_id, toks in doc_tokens.items():
            self.doc_len[doc_id] = len(toks)
            for term, tf in Counter(toks).items():
                self.postings[term][doc_id] = tf
        self.postings = dict(self.postings)
        self.N = len(doc_tokens)
        # document norms for lnc cosine weighting
        norms = defaultdict(float)
        for term, plist in self.postings.items():
            for d, tf in plist.items():
                norms[d] += (1 + math.log10(tf)) ** 2
        self.norm = {d: math.sqrt(v) or 1.0 for d, v in norms.items()}

    def df(self, term):
        return len(self.postings.get(term, {}))

    def idf(self, term):
        df = self.df(term)
        return math.log10(self.N / df) if df else 0.0

    @property
    def vocab_size(self):
        return len(self.postings)


def search_boolean(index: InvertedIndex, terms, mode="AND"):
    """Returns [(doc_id, score)] where score = total occurrences of query terms."""
    terms = list(dict.fromkeys(terms))
    if not terms:
        return []
    sets = [set(index.postings.get(t, {})) for t in terms]
    matched = set.intersection(*sets) if mode == "AND" else set.union(*sets)
    res = [(d, sum(index.postings[t].get(d, 0) for t in terms)) for d in matched]
    return sorted(res, key=lambda x: (-x[1], x[0]))


def search_tfidf(index: InvertedIndex, terms, top_k=10):
    """Ranked retrieval, lnc.ltc cosine scheme (Manning et al., IIR ch. 6)."""
    qtf = Counter(terms)
    wq = {t: (1 + math.log10(tf)) * index.idf(t) for t, tf in qtf.items() if t in index.postings}
    qnorm = math.sqrt(sum(w * w for w in wq.values())) or 1.0
    scores = defaultdict(float)
    for t, w in wq.items():
        for d, tf in index.postings[t].items():
            scores[d] += (w / qnorm) * ((1 + math.log10(tf)) / index.norm[d])
    ranked = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return ranked[:top_k]


def make_snippet(text: str, query_terms, opts: PreprocOptions, width=160):
    """Find the first word in the text whose processed form is a query term,
    return a window around it with matches in **bold** (markdown)."""
    qset = set(query_terms)
    matches = []
    for m in re.finditer(r"[A-Za-z0-9]+(?:[-'\u2019][A-Za-z0-9]+)*", text):
        proc = preprocess(m.group(0), opts)
        if any(p in qset for p in proc):
            matches.append(m)
    flat = " ".join(text.split())
    if not matches:
        return flat[: width * 2].replace("$", "\\$") + ("..." if len(flat) > width * 2 else "")
    # work on whitespace-normalised text so offsets stay consistent
    out_matches = []
    for m in re.finditer(r"[A-Za-z0-9]+(?:[-'\u2019][A-Za-z0-9]+)*", flat):
        proc = preprocess(m.group(0), opts)
        if any(p in qset for p in proc):
            out_matches.append(m)
    first = out_matches[0]
    start, end = max(0, first.start() - width), min(len(flat), first.end() + width)
    piece, offset, parts, pos = flat[start:end], start, [], 0
    for m in out_matches:
        if m.start() < start or m.end() > end:
            continue
        s, e = m.start() - offset, m.end() - offset
        parts.append(piece[pos:s])
        parts.append(f"**{piece[s:e]}**")
        pos = e
    parts.append(piece[pos:])
    snippet = "".join(parts).replace("$", "\\$")
    return ("..." if start > 0 else "") + snippet + ("..." if end < len(flat) else "")
