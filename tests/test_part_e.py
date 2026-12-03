"""
Tests for Part E (tolerant retrieval).

Run from the project folder:
    python -m unittest tests.test_part_e -v

Levels:
  1. Unit tests  - k-grams, wildcard post-filter, Levenshtein, Jaccard,
                   spelling correction, Soundex; checked against the worked
                   examples in IIR ch. 3 and lecture L4
  2. Data tests  - indexes built from the real sample-dataset vocabulary
  3. End-to-end  - runs the real Streamlit app headlessly and opens the tab
"""
import os
import random
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import ir_core as ir                                    # noqa: E402
from parts.tolerant_retrieval import (                  # noqa: E402
    EVAL_QUERIES, KGramIndex, TolerantIndex, evaluate, jaccard, kgrams, levenshtein,
    soundex, soundex_steps, spelling_correction, summarise, wildcard_query_kgrams,
    wildcard_search, wildcard_to_regex)


# --------------------------------------------------------------------------
# 1. Unit tests
# --------------------------------------------------------------------------

class TestKGrams(unittest.TestCase):
    def test_castle_trigrams(self):                     # IIR 3.2.2 / L4 slide 25
        self.assertEqual(kgrams("castle", 3), ["$ca", "cas", "ast", "stl", "tle", "le$"])

    def test_bigrams_and_short_terms(self):
        self.assertEqual(kgrams("on", 2), ["$o", "on", "n$"])
        self.assertEqual(kgrams("a", 3), ["$a$"])
        self.assertEqual(kgrams("ab", 3, pad=False), ["ab"])
        self.assertEqual(kgrams("aaaa", 2), ["$a", "aa", "a$"])   # distinct only

    def test_wildcard_query_kgrams(self):
        self.assertEqual(wildcard_query_kgrams("mon*", 2), ["$m", "mo", "on"])  # slide 27
        self.assertEqual(wildcard_query_kgrams("ret*val", 3), ["$re", "ret", "val", "al$"])
        self.assertEqual(wildcard_query_kgrams("*a*", 3), [])

    def test_regex(self):
        rx = wildcard_to_regex("s*ate")
        self.assertTrue(rx.match("state"))
        self.assertTrue(rx.match("senate"))
        self.assertFalse(rx.match("associate"))
        self.assertTrue(wildcard_to_regex("a.b*").match("a.bc"))    # '.' is literal
        self.assertFalse(wildcard_to_regex("a.b*").match("axbc"))


class TestWildcard(unittest.TestCase):
    VOCAB = ["moon", "month", "monday", "money", "lemon", "among", "mon", "salmon"]

    def test_moon_false_positive_k2(self):              # the lecture's example
        idx = KGramIndex(self.VOCAB, 2)
        r = wildcard_search(idx, "mon*")
        self.assertIn("moon", r.candidates)
        self.assertIn("moon", r.false_positives)
        self.assertEqual(r.matches, ["mon", "monday", "money", "month"])

    def test_leading_middle_and_multi(self):
        idx = KGramIndex(self.VOCAB + ["retrieval", "retrieve", "removal"], 3)
        self.assertEqual(wildcard_search(idx, "*mon").matches, ["lemon", "mon", "salmon"])
        self.assertEqual(wildcard_search(idx, "ret*val").matches, ["retrieval"])
        self.assertEqual(wildcard_search(idx, "r*e*al").matches, ["removal", "retrieval"])
        self.assertEqual(wildcard_search(idx, "ZZZ*").matches, [])

    def test_full_scan_fallback_is_still_correct(self):
        idx = KGramIndex(self.VOCAB, 3)
        r = wildcard_search(idx, "*o*")
        self.assertTrue(r.full_scan)
        self.assertEqual(r.matches, sorted(t for t in self.VOCAB if "o" in t))

    def test_matches_equal_brute_force(self):
        rng = random.Random(7)
        vocab = list({"".join(rng.choice("abcde") for _ in range(rng.randint(1, 7)))
                      for _ in range(400)})
        for k in (2, 3):
            idx = KGramIndex(vocab, k)
            for pat in ["a*", "*e", "ab*de", "*b*c*", "a*a", "*", "c*d*e", "abc"]:
                rx = wildcard_to_regex(pat)
                expected = sorted(t for t in vocab if rx.match(t))
                self.assertEqual(wildcard_search(idx, pat).matches, expected, (k, pat))


class TestEditDistance(unittest.TestCase):
    def test_lecture_examples(self):                    # L4 slide 33
        self.assertEqual(levenshtein("dof", "dog"), 1)
        self.assertEqual(levenshtein("cat", "act"), 2)
        self.assertEqual(levenshtein("cat", "act", transpositions=True), 1)
        self.assertEqual(levenshtein("cat", "dog"), 3)

    def test_edge_cases_and_symmetry(self):
        self.assertEqual(levenshtein("", ""), 0)
        self.assertEqual(levenshtein("", "abc"), 3)
        self.assertEqual(levenshtein("kitten", "sitting"), 3)
        rng = random.Random(1)
        for _ in range(200):
            a = "".join(rng.choice("abc") for _ in range(rng.randint(0, 6)))
            b = "".join(rng.choice("abc") for _ in range(rng.randint(0, 6)))
            self.assertEqual(levenshtein(a, b), levenshtein(b, a))
            self.assertLessEqual(levenshtein(a, b, True), levenshtein(a, b))
            self.assertGreaterEqual(levenshtein(a, b), abs(len(a) - len(b)))

    def test_matrix(self):
        d, m = levenshtein("fast", "cats", return_matrix=True)
        self.assertEqual(d, 3)                           # IIR fig. 3.6
        self.assertEqual(m[0], [0, 1, 2, 3, 4])
        self.assertEqual([row[0] for row in m], [0, 1, 2, 3, 4])

    def test_jaccard(self):                              # L4 slide 51: november / december
        a, b = kgrams("november", 3, pad=False), kgrams("december", 3, pad=False)
        self.assertEqual(len(set(a) & set(b)), 3)
        self.assertAlmostEqual(jaccard(a, b), 3 / 9)
        self.assertEqual(jaccard([], []), 0.0)
        self.assertEqual(jaccard("ab", "ab"), 1.0)


class TestSpellingCorrection(unittest.TestCase):
    def setUp(self):
        self.df = {"boardroom": 3, "border": 5, "broom": 1, "aboard": 2, "bordroom": 0}
        del self.df["bordroom"]
        self.idx = KGramIndex(self.df, 2)

    def test_bordroom(self):                             # L4 slide 49
        r = spelling_correction(self.idx, self.df, "bordroom", jaccard_min=0.3)
        self.assertEqual(r.best, "boardroom")
        self.assertFalse(r.in_vocabulary)
        self.assertLessEqual(r.edit_computations, len(self.df))

    def test_threshold_filters_before_edit_distance(self):
        strict = spelling_correction(self.idx, self.df, "bordroom", jaccard_min=0.9)
        self.assertEqual(strict.edit_computations, 0)
        self.assertIsNone(strict.best)

    def test_tie_broken_by_document_frequency(self):
        df = {"cart": 1, "card": 9}
        r = spelling_correction(KGramIndex(df, 2), df, "carx", jaccard_min=0.0)
        self.assertEqual(r.suggestions, ["card", "cart"])

    def test_max_edit(self):
        r = spelling_correction(self.idx, self.df, "bordroom", jaccard_min=0.0, max_edit=0)
        self.assertEqual(r.suggestions, [])


class TestSoundex(unittest.TestCase):
    def test_lecture_examples(self):                     # L4 slides 60-61
        self.assertEqual(soundex("Herman"), "H655")
        self.assertEqual(soundex("Hermann"), "H655")
        self.assertEqual(soundex("Skill"), "S240")
        self.assertEqual(soundex("Skill", "american"), "S400")
        self.assertEqual(soundex("Preparation"), "P616")
        self.assertEqual(soundex("Accommodation"), "A253")
        self.assertEqual(soundex("Square"), "S260")

    def test_steps_shown_on_slides(self):
        steps = dict(soundex_steps("Hermann"))
        self.assertEqual(steps["2. Letters -> digits"], "H065055")
        self.assertEqual(steps["3. Collapse repeated digits"], "H06505")

    def test_american_reference_values(self):
        for word, code in [("Robert", "R163"), ("Rupert", "R163"), ("Ashcraft", "A261"),
                           ("Tymczak", "T522"), ("Pfister", "P236"), ("Lee", "L000")]:
            self.assertEqual(soundex(word, "american"), code, word)

    def test_names_that_sound_alike(self):
        self.assertEqual(soundex("smith"), soundex("smyth"))
        self.assertEqual(soundex("stephen"), soundex("steven"))
        self.assertEqual(soundex(""), "")
        self.assertEqual(soundex("123"), "")


# --------------------------------------------------------------------------
# 2. Data tests (real sample dataset)
# --------------------------------------------------------------------------

class TestRealDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        docs, _ = ir.load_folder(os.path.join(ROOT, "dataset"))
        opts = ir.PreprocOptions(normalize="none")
        cls.df = {}
        for d in docs:
            for t in set(ir.preprocess(d["text"], opts)):
                cls.df[t] = cls.df.get(t, 0) + 1
        cls.ti = TolerantIndex(cls.df, 3)

    def test_eval_terms_exist(self):
        missing = [q.expected for q in EVAL_QUERIES if q.expected not in self.df]
        self.assertEqual(missing, [])

    def test_wildcards_complete_and_sound(self):
        for pat in ["elect*", "*tion", "gov*ent", "s*ate", "pr*s*nt", "c*mp*r"]:
            rx = wildcard_to_regex(pat)
            self.assertEqual(self.ti.wildcard(pat).matches,
                             sorted(t for t in self.df if rx.match(t)), pat)

    def test_some_corrections(self):
        for wrong, right in [("gavernment", "government"), ("parliment", "parliament"),
                             ("teknology", "technology")]:
            self.assertEqual(self.ti.correct(wrong).best, right)
        self.assertIn("smith", [t for t, _, _ in self.ti.phonetic("smyth").matches])

    def test_evaluation_rows(self):
        rows, skipped = evaluate(self.ti, EVAL_QUERIES, repeats=1)
        self.assertEqual(skipped, [])
        n_corr = sum(q.kind != "wildcard" for q in EVAL_QUERIES)
        n_wild = sum(q.kind == "wildcard" for q in EVAL_QUERIES)
        self.assertEqual(len(rows), 3 * n_corr + n_wild)
        self.assertTrue(all(r["AllCorrect"] for r in rows if r["Kind"] == "wildcard"))
        methods = {s["Method"] for s in summarise(rows)}
        self.assertEqual(methods, {"k-gram + edit distance", "brute-force edit distance",
                                   "Soundex (IIR)", "k-gram + post-filter"})


# --------------------------------------------------------------------------
# 3. End-to-end: the real app, headless
# --------------------------------------------------------------------------

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


@unittest.skipIf(AppTest is None, "streamlit is not installed")
class TestAppEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=300).run()
        [b for b in cls.at.button if "sample" in b.label.lower()][0].click().run()

    def test_tab_present_and_no_errors(self):
        self.assertIn("Part E - Tolerant Retrieval", [t.label for t in self.at.tabs])
        self.assertEqual(list(self.at.exception), [])
        self.assertEqual([e.value for e in self.at.error], [])

    def test_inputs_and_evaluation(self):
        at = self.at
        at.text_input(key="pe_query").input("parliment c*mp*r").run()
        at.text_input(key="pe_wild").input("c*mp*r").run()
        at.text_input(key="pe_spell").input("committee").run()   # repeated letters
        at.text_input(key="pe_soundex").input("Skill").run()
        at.selectbox(key="pe_k").set_value(2).run()
        at.checkbox(key="pe_transp").check().run()
        at.radio(key="pe_fallback").set_value("soundex").run()
        self.assertEqual(list(at.exception), [], at.exception)
        at.button(key="pe_run_eval").click().run()
        self.assertEqual(list(at.exception), [], at.exception)
        rows, skipped, sweep = at.session_state["pe_eval"]
        self.assertEqual(skipped, [])
        self.assertGreater(len(rows), 50)
        self.assertTrue(any("Inference (measured)" in i.value for i in at.info))

    def test_stemming_keeps_surface_words(self):
        at = self.at
        at.radio(key="opt_norm").set_value("stem").run()          # sidebar: Porter stemming
        at.text_input(key="pe_wild").input("elect*").run()
        self.assertEqual(list(at.exception), [], at.exception)
        tables = [df.value for df in at.dataframe]
        terms = {t for tb in tables if "Term" in getattr(tb, "columns", [])
                 for t in tb["Term"]}
        self.assertIn("election", terms)        # surface word, not the stem 'elect'
        self.assertTrue(all(re.match(r"^elect", t) for t in terms if t.startswith("ele")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
