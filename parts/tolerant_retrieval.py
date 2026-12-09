"""
Part E - Tolerant retrieval (plain Python, no Streamlit).

Implements the techniques of Manning, Raghavan & Schuetze, *Introduction to
Information Retrieval* (IIR), chapter 3, as taught in lecture L4:

  * k-gram index over the vocabulary                     (IIR 3.2.2)
  * wildcard queries via the k-gram index + post-filter  (IIR 3.2.2)
  * Levenshtein edit distance (dynamic programming)      (IIR 3.3.3)
  * spelling correction: k-gram candidates, Jaccard
    threshold, then ranking by edit distance             (IIR 3.3.4)
  * Soundex phonetic matching                            (IIR 3.4)

The UI is in parts/part_e_tolerant_retrieval.py. This file does not know
about documents: it works on a vocabulary (term -> document frequency). The
tab maps the terms it returns to documents through the shared inverted index.

Written by Group 10 for IR Assignment 1 from the textbook/lecture algorithms;
no third-party code was copied.
"""
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field

BOUNDARY = "$"          # marks the start and end of a term in k-grams


# --------------------------------------------------------------------------
# 1. k-grams and the k-gram index
# --------------------------------------------------------------------------

def kgrams(term, k=3, pad=True):
    """Ordered list of the distinct k-grams of `term`.

    With pad=True the term is wrapped in '$' so that the k-grams also record
    where the word starts and ends: castle -> $ca cas ast stl tle le$ (k=3).
    A term shorter than k still yields its padded k-grams ($a, a$ for "a").
    """
    s = f"{BOUNDARY}{term}{BOUNDARY}" if pad else term
    if len(s) < k:
        return [s] if s else []
    return list(dict.fromkeys(s[i:i + k] for i in range(len(s) - k + 1)))


class KGramIndex:
    """Second inverted index: k-gram -> set of vocabulary terms containing it."""

    def __init__(self, terms, k=3):
        self.k = k
        self.postings = defaultdict(set)
        self.term_grams = {}            # cached k-gram sets, reused for Jaccard
        for t in terms:
            grams = kgrams(t, k)
            self.term_grams[t] = frozenset(grams)
            for g in grams:
                self.postings[g].add(t)
        self.postings = dict(self.postings)

    def __len__(self):
        return len(self.postings)

    def terms_with(self, gram):
        return self.postings.get(gram, set())


# --------------------------------------------------------------------------
# 2. Wildcard queries
# --------------------------------------------------------------------------

def wildcard_to_regex(pattern):
    """'ret*val' -> regex that must match the whole term. Used to post-filter."""
    return re.compile("^" + ".*".join(re.escape(p) for p in pattern.split("*")) + "$")


def wildcard_query_kgrams(pattern, k):
    """k-grams the query *must* contain, e.g. ret*val (k=3) -> $re ret val al$.

    The pattern is padded with '$' and split at every '*'. Only the literal
    pieces produce k-grams, because a '*' can stand for anything. A piece
    shorter than k produces none (e.g. 'a*' with k=3 gives only '$a', which is
    too short), so a pattern like '*a*' gives an empty list.
    """
    grams = []
    for piece in f"{BOUNDARY}{pattern}{BOUNDARY}".split("*"):
        grams.extend(piece[i:i + k] for i in range(len(piece) - k + 1))
    return list(dict.fromkeys(grams))


@dataclass
class WildcardResult:
    pattern: str
    query_kgrams: list            # the k-grams that were ANDed
    gram_sizes: dict              # k-gram -> number of terms in its postings list
    candidates: list              # terms containing every k-gram (superset)
    matches: list                 # candidates that survive the post-filter
    false_positives: list         # candidates removed by the post-filter
    full_scan: bool               # True when no k-gram could be used
    elapsed_ms: float


def wildcard_search(index, pattern):
    """Answer a wildcard query (any number of '*') with the k-gram index.

    Step 1  turn the pattern into the k-grams it must contain.
    Step 2  AND their postings lists (intersect sets of terms), smallest first.
    Step 3  post-filter: the AND only says each k-gram occurs *somewhere* in
            the term, not in the right order or position. Lecture example
            (k=2): mon* -> $m AND mo AND on also returns 'moon', which does
            not start with 'mon'. So every candidate is checked against the
            pattern itself and the false matches are reported.
    """
    t0 = time.perf_counter()
    pattern = pattern.strip().lower()
    grams = wildcard_query_kgrams(pattern, index.k)
    sizes = {g: len(index.terms_with(g)) for g in grams}
    if grams:
        ordered = sorted(grams, key=lambda g: sizes[g])      # cheapest AND first
        cand = set(index.terms_with(ordered[0]))
        for g in ordered[1:]:
            if not cand:
                break
            cand &= index.terms_with(g)
        full_scan = False
    else:
        cand = set(index.term_grams)                          # nothing to filter on
        full_scan = True
    rx = wildcard_to_regex(pattern)
    matches = sorted(t for t in cand if rx.match(t))
    fps = sorted(t for t in cand if not rx.match(t))
    return WildcardResult(pattern, grams, sizes, sorted(cand), matches, fps,
                          full_scan, (time.perf_counter() - t0) * 1000)


# --------------------------------------------------------------------------
# 3. Edit distance and Jaccard coefficient
# --------------------------------------------------------------------------

def levenshtein(a, b, transpositions=False, return_matrix=False):
    """Minimum number of insert / delete / replace operations turning a into b.

    m[i][j] = distance between the first i characters of a and the first j
    characters of b:
        m[i][0] = i,  m[0][j] = j
        m[i][j] = min( m[i-1][j]   + 1,                  # delete a[i]
                       m[i][j-1]   + 1,                  # insert b[j]
                       m[i-1][j-1] + (a[i] != b[j]) )    # replace / copy
    With transpositions=True a swap of two adjacent letters also costs 1
    (optimal-string-alignment / Damerau variant): cat -> act = 1 instead of 2.
    Time and space O(|a| * |b|).
    """
    rows, cols = len(a) + 1, len(b) + 1
    m = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        m[i][0] = i
    for j in range(cols):
        m[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            m[i][j] = min(m[i - 1][j] + 1, m[i][j - 1] + 1, m[i - 1][j - 1] + cost)
            if (transpositions and i > 1 and j > 1
                    and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]):
                m[i][j] = min(m[i][j], m[i - 2][j - 2] + 1)
    return (m[-1][-1], m) if return_matrix else m[-1][-1]


def jaccard(x, y):
    """|X intersect Y| / |X union Y|; 1 for identical sets, 0 for disjoint."""
    x, y = set(x), set(y)
    union = len(x | y)
    return len(x & y) / union if union else 0.0


# --------------------------------------------------------------------------
# 4. Spelling correction
# --------------------------------------------------------------------------

@dataclass
class Candidate:
    term: str
    shared_kgrams: int
    jaccard: float
    edit_distance: object         # int, or None if not computed (failed Jaccard)
    df: int
    kept: bool                    # passed both the Jaccard and the edit filter


@dataclass
class SpellResult:
    query: str
    in_vocabulary: bool
    query_kgrams: list
    terms_sharing_a_kgram: int    # candidates before the Jaccard threshold
    candidates: list              # [Candidate], ranked; filtered ones at the end
    suggestions: list             # ranked terms that passed every filter
    edit_computations: int        # how many edit distances were computed
    elapsed_ms: float

    @property
    def best(self):
        return self.suggestions[0] if self.suggestions else None


def _rank_key(c):
    # nearest first; ties -> more common term (higher df), then higher overlap
    return (c.edit_distance, -c.df, -c.jaccard, c.term)


def spelling_correction(index, df, query, jaccard_min=0.3, max_edit=2,
                        top_n=5, transpositions=False):
    """Isolated-term correction (IIR 3.3.4).

    1. k-grams of the query; every term sharing at least one k-gram is found
       through the k-gram index while counting how many it shares.
    2. Jaccard(query k-grams, term k-grams) >= jaccard_min keeps a candidate.
       This is the cheap filter that avoids computing edit distance against
       the whole vocabulary.
    3. Edit distance only for the survivors; keep those <= max_edit.
    4. Rank by edit distance, then document frequency (more common wins).
    """
    t0 = time.perf_counter()
    query = query.strip().lower()
    qgrams = kgrams(query, index.k)
    qset = set(qgrams)
    shared = Counter()
    for g in qset:
        for t in index.terms_with(g):
            shared[t] += 1

    cands, computed = [], 0
    for t, n in shared.items():
        # |X u Y| = |X| + |Y| - |X n Y|, so no set union is needed
        j = n / (len(qset) + len(index.term_grams[t]) - n)
        if j >= jaccard_min:
            d = levenshtein(query, t, transpositions)
            computed += 1
            cands.append(Candidate(t, n, j, d, df.get(t, 0), d <= max_edit))
        else:
            cands.append(Candidate(t, n, j, None, df.get(t, 0), False))
    kept = sorted((c for c in cands if c.kept), key=_rank_key)
    near = sorted((c for c in cands if not c.kept and c.edit_distance is not None),
                  key=_rank_key)
    dropped = sorted((c for c in cands if c.edit_distance is None),
                     key=lambda c: (-c.jaccard, c.term))
    return SpellResult(query, query in index.term_grams, qgrams, len(shared),
                       kept + near + dropped, [c.term for c in kept[:top_n]],
                       computed, (time.perf_counter() - t0) * 1000)


def spelling_correction_bruteforce(df, query, max_edit=2, top_n=5, transpositions=False):
    """Baseline without the k-gram filter: edit distance to EVERY term."""
    t0 = time.perf_counter()
    query = query.strip().lower()
    scored = []
    for t, f in df.items():
        d = levenshtein(query, t, transpositions)
        if d <= max_edit:
            scored.append(Candidate(t, 0, 0.0, d, f, True))
    scored.sort(key=lambda c: (c.edit_distance, -c.df, c.term))
    return [c.term for c in scored[:top_n]], len(df), (time.perf_counter() - t0) * 1000


# --------------------------------------------------------------------------
# 5. Soundex
# --------------------------------------------------------------------------

SOUNDEX_CODES = {
    **dict.fromkeys("aeiouhwy", "0"),
    **dict.fromkeys("bfpv", "1"),
    **dict.fromkeys("cgjkqsxz", "2"),
    **dict.fromkeys("dt", "3"),
    "l": "4",
    **dict.fromkeys("mn", "5"),
    "r": "6",
}


def soundex_steps(word, variant="iir"):
    """Return [(step description, value)] ending with the 4-character code.

    variant="iir"      : algorithm exactly as in IIR 3.4 / lecture L4
        1 keep the first letter; 2 map the other letters to digits
        (a e i o u h w y -> 0); 3 collapse runs of the same digit;
        4 remove zeros; 5 pad with zeros / cut to 4 characters.
        Hermann -> H065055 -> H06505 -> H655 -> H655.  Skill -> S240.
    variant="american" : the US-census rule used by most databases. The first
        letter's own code counts when collapsing (so S-k in "Skill" merges),
        and h / w do not separate equal digits. Skill -> S400.
    Returns [] for words with no letters.
    """
    w = "".join(ch for ch in word.lower() if ch.isalpha() and ch in SOUNDEX_CODES)
    if not w:
        return []
    first = w[0].upper()
    if variant == "iir":
        digits = "".join(SOUNDEX_CODES[ch] for ch in w[1:])
        collapsed = re.sub(r"(\d)\1+", r"\1", digits)
        no_zero = collapsed.replace("0", "")
        code = (first + no_zero + "000")[:4]
        return [("1. Keep first letter", first),
                ("2. Letters -> digits", first + digits),
                ("3. Collapse repeated digits", first + collapsed),
                ("4. Remove zeros", first + no_zero),
                ("5. Pad / cut to 4", code)]
    # American Soundex
    out, prev = [], SOUNDEX_CODES[w[0]]
    for ch in w[1:]:
        c = SOUNDEX_CODES[ch]
        if ch in "hw":              # transparent: does not reset `prev`
            continue
        if c == "0":                # vowel: separates two equal consonant codes
            prev = "0"
            continue
        if c != prev:
            out.append(c)
        prev = c
    code = (first + "".join(out) + "000")[:4]
    return [("1. Keep first letter (its code still counts)", first),
            ("2. Digits; skip h/w, vowels separate, drop repeats", first + "".join(out)),
            ("3. Pad / cut to 4", code)]


def soundex(word, variant="iir"):
    steps = soundex_steps(word, variant)
    return steps[-1][1] if steps else ""


class SoundexIndex:
    """Soundex code -> set of vocabulary terms with that code."""

    def __init__(self, terms, variant="iir"):
        self.variant = variant
        self.postings = defaultdict(set)
        for t in terms:
            code = soundex(t, variant)
            if code and t[0].isalpha():
                self.postings[code].add(t)
        self.postings = dict(self.postings)

    def __len__(self):
        return len(self.postings)


@dataclass
class PhoneticResult:
    query: str
    code: str
    steps: list
    matches: list                 # [(term, edit distance to query, df)], nearest first
    elapsed_ms: float


def phonetic_search(sx_index, df, query):
    t0 = time.perf_counter()
    query = query.strip().lower()
    steps = soundex_steps(query, sx_index.variant)
    code = steps[-1][1] if steps else ""
    terms = sx_index.postings.get(code, set())
    matches = sorted(((t, levenshtein(query, t), df.get(t, 0)) for t in terms),
                     key=lambda r: (r[1], -r[2], r[0]))
    return PhoneticResult(query, code, steps, matches, (time.perf_counter() - t0) * 1000)


# --------------------------------------------------------------------------
# 6. Everything together
# --------------------------------------------------------------------------

class TolerantIndex:
    """All Part E indexes over one vocabulary.

    term_df: {term: document frequency}. Terms should be lowercased surface
    words (NOT stemmed), so that wildcards and suggestions are real words.
    """

    def __init__(self, term_df, k=3):
        t0 = time.perf_counter()
        self.df = dict(term_df)
        self.kgram = KGramIndex(self.df, k)
        self.soundex = {v: SoundexIndex(self.df, v) for v in ("iir", "american")}
        self.build_ms = (time.perf_counter() - t0) * 1000

    @property
    def k(self):
        return self.kgram.k

    def wildcard(self, pattern):
        return wildcard_search(self.kgram, pattern)

    def correct(self, term, **kw):
        return spelling_correction(self.kgram, self.df, term, **kw)

    def correct_bruteforce(self, term, **kw):
        return spelling_correction_bruteforce(self.df, term, **kw)

    def phonetic(self, term, variant="iir"):
        return phonetic_search(self.soundex[variant], self.df, term)

    def expand(self, word, fallback="edit", **kw):
        """Map one query word to vocabulary terms.

        Returns (method, terms):
          '*' in word          -> ('wildcard', all matches)
          word in vocabulary   -> ('exact', [word])
          otherwise            -> ('edit', [best correction]) or
                                  ('soundex', terms with the same code,
                                   nearest first) depending on `fallback`.
        """
        word = word.strip().lower()
        if "*" in word:
            return "wildcard", self.wildcard(word).matches
        if word in self.df:
            return "exact", [word]
        if fallback == "soundex":
            return "soundex", [t for t, _, _ in self.phonetic(word).matches]
        if fallback == "edit":
            best = self.correct(word, **kw).best
            return "edit", [best] if best else []
        return "none", []


# --------------------------------------------------------------------------
# 7. Evaluation
# --------------------------------------------------------------------------

@dataclass
class EvalQuery:
    kind: str          # "spelling" | "wildcard" | "phonetic"
    query: str
    expected: str      # the term the user meant (must be in the vocabulary)
    note: str = ""     # the kind of error, for the results table


# Labelled queries for the sample BBC dataset. Every expected term occurs in
# the dataset. The list was written before tuning any parameter and keeps the
# queries that fail, because the failures are part of the evaluation.
EVAL_QUERIES = [
    # --- spelling errors: one edit ---
    EvalQuery("spelling", "gavernment", "government", "substitution"),
    EvalQuery("spelling", "goverment", "government", "deletion"),
    EvalQuery("spelling", "parliment", "parliament", "deletion"),
    EvalQuery("spelling", "minster", "minister", "deletion"),
    EvalQuery("spelling", "comittee", "committee", "deletion"),
    EvalQuery("spelling", "seperate", "separate", "substitution"),
    EvalQuery("spelling", "neccessary", "necessary", "insertion"),
    EvalQuery("spelling", "definately", "definitely", "substitution"),
    EvalQuery("spelling", "manchestor", "manchester", "substitution"),
    EvalQuery("spelling", "liverpol", "liverpool", "deletion"),
    EvalQuery("spelling", "chancelor", "chancellor", "deletion"),
    EvalQuery("spelling", "musik", "music", "substitution, short word"),
    EvalQuery("spelling", "fillm", "film", "insertion, short word"),
    EvalQuery("spelling", "albm", "album", "deletion, short word"),
    EvalQuery("spelling", "labor", "labour", "US/UK variant"),
    # --- transpositions (cost 2 in plain Levenshtein) ---
    EvalQuery("spelling", "electoin", "election", "transposition"),
    EvalQuery("spelling", "recieve", "receive", "transposition"),
    EvalQuery("spelling", "beleive", "believe", "transposition"),
    EvalQuery("spelling", "buisness", "business", "transposition"),
    # --- two or more edits ---
    EvalQuery("spelling", "teknology", "technology", "2 edits, sounds alike"),
    EvalQuery("spelling", "softwear", "software", "2 edits, sounds alike"),
    EvalQuery("spelling", "kompyuter", "computer", "3+ edits, first letter wrong"),
    # --- real-word error: the typo is itself a vocabulary word ---
    EvalQuery("spelling", "spot", "sport", "real-word error"),
    # --- names typed by sound ---
    EvalQuery("phonetic", "smyth", "smith", "name, sounds alike"),
    EvalQuery("phonetic", "jonson", "johnson", "name, sounds alike"),
    EvalQuery("phonetic", "blare", "blair", "name, sounds alike"),
    EvalQuery("phonetic", "stefen", "stephen", "name, two valid spellings"),
    EvalQuery("phonetic", "filips", "phillips", "name, first letter differs"),
    # --- wildcard queries ---
    EvalQuery("wildcard", "elect*", "election", "trailing *"),
    EvalQuery("wildcard", "mon*", "monday", "trailing *"),
    EvalQuery("wildcard", "*tion", "election", "leading *"),
    EvalQuery("wildcard", "*ball", "football", "leading *"),
    EvalQuery("wildcard", "gov*ent", "government", "middle *"),
    EvalQuery("wildcard", "s*ate", "state", "middle *, false positives"),
    EvalQuery("wildcard", "pr*s*nt", "president", "two *, false positives"),
    EvalQuery("wildcard", "t*ch*", "technology", "two *, short pieces"),
    EvalQuery("wildcard", "c*mp*r", "computer", "pieces shorter than k"),
]


def _median_ms(fn, repeats):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return times[len(times) // 2]


def evaluate(tindex, queries, jaccard_min=0.3, max_edit=2, top_n=5,
             transpositions=False, repeats=5):
    """Run the labelled query set through every method that applies.

    For a spelling query all three correctors are scored (k-gram + edit
    distance, brute-force edit distance, Soundex) so they can be compared.
    'Top-1' means the expected term is the first suggestion; 'Top-5' that it
    is among the first five. Times are medians over `repeats` runs.
    Queries whose expected term is not in the vocabulary are skipped and
    reported, so the table never shows invented results.
    """
    rows, skipped = [], []
    kw = dict(jaccard_min=jaccard_min, max_edit=max_edit, top_n=top_n,
              transpositions=transpositions)
    for q in queries:
        if q.expected not in tindex.df:
            skipped.append(q)
            continue
        if q.kind == "wildcard":
            r = tindex.wildcard(q.query)
            rx = wildcard_to_regex(q.query)
            rows.append(dict(
                Kind="wildcard", Query=q.query, Expected=q.expected, Error=q.note,
                Method="k-gram + post-filter",
                Output=", ".join(r.matches[:8]) + (" ..." if len(r.matches) > 8 else ""),
                Candidates=len(r.candidates), FalsePositives=len(r.false_positives),
                Matches=len(r.matches), FullScan=r.full_scan,
                Top1=None, Top5=q.expected in r.matches,
                AllCorrect=all(rx.match(t) for t in r.matches),
                ms=_median_ms(lambda: tindex.wildcard(q.query), repeats)))
            continue
        # spelling and phonetic queries: compare all correctors
        sr = tindex.correct(q.query, **kw)
        bf, _, _ = tindex.correct_bruteforce(q.query, max_edit=max_edit, top_n=top_n,
                                             transpositions=transpositions)
        ph = [t for t, _, _ in tindex.phonetic(q.query).matches]
        for method, out, cands, fn in (
            ("k-gram + edit distance", sr.suggestions, sr.edit_computations,
             lambda: tindex.correct(q.query, **kw)),
            ("brute-force edit distance", bf, len(tindex.df),
             lambda: tindex.correct_bruteforce(q.query, max_edit=max_edit,
                                               top_n=top_n, transpositions=transpositions)),
            ("Soundex (IIR)", ph[:top_n], len(ph),
             lambda: tindex.phonetic(q.query)),
        ):
            rows.append(dict(
                Kind=q.kind, Query=q.query, Expected=q.expected, Error=q.note,
                Method=method, Output=", ".join(out[:top_n]) or "-",
                Candidates=cands, FalsePositives=None, Matches=len(out),
                Top1=bool(out) and out[0] == q.expected, Top5=q.expected in out[:top_n],
                AllCorrect=None, ms=_median_ms(fn, repeats)))
    return rows, skipped


def summarise(rows):
    """One row per method: accuracy and median time."""
    by = defaultdict(list)
    for r in rows:
        by[(r["Kind"] if r["Kind"] == "wildcard" else "correction", r["Method"])].append(r)
    out = []
    for (group, method), rs in sorted(by.items()):
        times = sorted(r["ms"] for r in rs)
        top1 = [r["Top1"] for r in rs if r["Top1"] is not None]
        out.append(dict(
            Task=group, Method=method, Queries=len(rs),
            **{"Top-1 accuracy": (sum(top1) / len(top1)) if top1 else None,
               "Found in top 5 / matches": sum(r["Top5"] for r in rs) / len(rs),
               "Median ms": times[len(times) // 2],
               "Avg candidates": sum(r["Candidates"] for r in rs) / len(rs)}))
    return out


def parameter_sweep(term_df, queries, ks=(2, 3, 4), thresholds=(0.2, 0.3, 0.4, 0.5),
                    max_edit=2):
    """How k and the Jaccard threshold trade accuracy for work (spelling only)."""
    spell = [q for q in queries if q.kind in ("spelling", "phonetic") and q.expected in term_df]
    out = []
    for k in ks:
        ti = TolerantIndex(term_df, k)
        for th in thresholds:
            top1 = comp = 0
            t0 = time.perf_counter()
            for q in spell:
                r = ti.correct(q.query, jaccard_min=th, max_edit=max_edit)
                top1 += r.best == q.expected
                comp += r.edit_computations
            ms = (time.perf_counter() - t0) * 1000
            out.append({"k": k, "Jaccard threshold": th, "Queries": len(spell),
                        "Top-1 accuracy": top1 / len(spell) if spell else None,
                        "Avg edit-distance computations": comp / len(spell) if spell else 0,
                        "Total ms": ms, "k-grams in index": len(ti.kgram)})
    return out
