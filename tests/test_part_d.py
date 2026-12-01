"""
Tests for Part D (BST vs B-Tree dictionary search).

Run from the project folder:
    python -m unittest tests.test_part_d -v

Levels:
  1. Unit tests      - BST / B-Tree insert, search, prefix search, invariants
  2. Data tests      - both trees built from the real sample-dataset vocabulary
  3. Timing helpers  - the query timing table used by the Streamlit tab
  4. End-to-end      - runs the real Streamlit app headlessly and opens the tab
"""
import os
import random
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import ir_core as ir                                   # noqa: E402
from parts.dict_trees import BST, BTree                # noqa: E402


def random_words(rng, n):
    return list({"".join(rng.choice("abcd") for _ in range(rng.randint(1, 5)))
                 for _ in range(n)})


def check_btree_invariants(tc, tree):
    """Sorted keys, 2t-1 max keys, t-1 min keys (non-root), k+1 children,
    every leaf at the same depth."""
    leaf_depths = set()

    def walk(node, depth, is_root):
        tc.assertEqual(node.keys, sorted(node.keys))
        tc.assertLessEqual(len(node.keys), 2 * tree.t - 1)
        if not is_root:
            tc.assertGreaterEqual(len(node.keys), tree.t - 1)
        if node.leaf:
            leaf_depths.add(depth)
        else:
            tc.assertEqual(len(node.children), len(node.keys) + 1)
            for c in node.children:
                walk(c, depth + 1, False)

    walk(tree.root, 1, True)
    tc.assertLessEqual(len(leaf_depths), 1, "leaves at different depths")


# --------------------------------------------------------------------------
# 1. Unit tests
# --------------------------------------------------------------------------

class TestTreesUnit(unittest.TestCase):
    def test_empty_trees(self):
        for tree in (BST(), BTree(3)):
            self.assertFalse(tree.search("x").found)
            self.assertEqual(tree.height(), 0)
            self.assertEqual(tree.prefix_search("a")[0], [])

    def test_small_example(self):
        words = ["market", "film", "sport", "bank", "labour", "rugby", "vote"]
        for tree in (BST(), BTree(2)):
            for w in words:
                tree.insert(w, w.upper())
            self.assertEqual(tree.size, 7)
            r = tree.search("labour")
            self.assertTrue(r.found)
            self.assertEqual(r.value, "LABOUR")
            self.assertFalse(tree.search("zebra").found)
        # BST from this order is perfectly balanced: market -> film -> labour
        self.assertEqual(BST_path(words, "labour"), ["market", "film", "labour"])

    def test_duplicate_insert_updates_value(self):
        for tree in (BST(), BTree(2)):
            tree.insert("a", 1)
            tree.insert("a", 2)
            self.assertEqual(tree.size, 1)
            self.assertEqual(tree.search("a").value, 2)

    def test_sorted_insert_makes_bst_degenerate_but_not_btree(self):
        words = [f"w{i:04d}" for i in range(500)]
        bst, bt = BST(), BTree(3)
        for w in words:
            bst.insert(w)
            bt.insert(w)
        self.assertEqual(bst.height(), 500)            # a linked list
        self.assertLessEqual(bt.height(), 6)           # log_3(250) + 1 ~ 6
        self.assertEqual(bst.search("w0499").comparisons, 500)

    def test_btree_rejects_bad_degree(self):
        with self.assertRaises(ValueError):
            BTree(1)

    def test_random_against_sorted_list(self):
        """200 random trials: every tree must agree with a plain sorted list."""
        rng = random.Random(1)
        for trial in range(200):
            words = random_words(rng, rng.randint(0, 300))
            order = sorted(words) if trial % 3 == 0 else rng.sample(words, len(words))
            trees = [BST(), BTree(2), BTree(3), BTree(5)]
            for w in order:
                for tree in trees:
                    tree.insert(w, w.upper())
            ref = sorted(words)
            for tree in trees:
                self.assertEqual(tree.size, len(ref))
                for w in ref:
                    r = tree.search(w)
                    self.assertTrue(r.found)
                    self.assertEqual(r.value, w.upper())
                for missing in ("zz", "", "e", "abcde_"):
                    if missing not in ref:
                        self.assertFalse(tree.search(missing).found)
                for prefix in ("", "a", "ab", "abc", "d", "dd", "e", "ba"):
                    got, _ = tree.prefix_search(prefix)
                    self.assertEqual(got, [w for w in ref if w.startswith(prefix)])
                if isinstance(tree, BTree):
                    check_btree_invariants(self, tree)


def BST_path(words, key):
    t = BST()
    for w in words:
        t.insert(w)
    return t.search(key).path


# --------------------------------------------------------------------------
# 2. Real dataset
# --------------------------------------------------------------------------

class TestRealVocabulary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        docs, _ = ir.load_folder(os.path.join(ROOT, "dataset"))
        cls.docs = docs
        cls.index = ir.InvertedIndex(
            {i: ir.preprocess(d["text"], ir.PreprocOptions()) for i, d in enumerate(docs)})
        cls.terms = sorted(cls.index.postings)

    def test_dataset_loaded(self):
        self.assertEqual(len(self.docs), 60)
        self.assertGreater(len(self.terms), 1000)

    def test_both_trees_find_every_term_with_its_postings(self):
        shuffled = self.terms[:]
        random.Random(42).shuffle(shuffled)
        for order in (self.terms, shuffled):
            bst, bt = BST(), BTree(3)
            for term in order:
                bst.insert(term, self.index.postings[term])
                bt.insert(term, self.index.postings[term])
            check_btree_invariants(self, bt)
            for term in self.terms:
                rb, rt = bst.search(term), bt.search(term)
                self.assertTrue(rb.found and rt.found, term)
                self.assertIs(rb.value, self.index.postings[term])
                self.assertIs(rt.value, self.index.postings[term])

    def test_known_term_election(self):
        bt = BTree(3)
        for term in self.terms:
            bt.insert(term, self.index.postings[term])
        r = bt.search("election")
        self.assertTrue(r.found)
        names = {self.docs[d]["name"] for d in r.value}
        self.assertIn("politics_034.pdf", names)
        self.assertTrue(all("politics" in n for n in names))


# --------------------------------------------------------------------------
# 3. Timing helpers used by the tab
# --------------------------------------------------------------------------

class TestTimingHelpers(unittest.TestCase):
    def test_retrieve_docs_sorted_by_tf(self):
        from parts.part_d_bst_btree import retrieve_docs
        got = retrieve_docs({0: 1, 1: 5, 2: 5}, ["a", "b", "c"])
        self.assertEqual(got, [("b", 5), ("c", 5), ("a", 1)])

    def test_time_queries_rows(self):
        from parts.part_d_bst_btree import time_queries
        bst, bt = BST(), BTree(2)
        for i, w in enumerate(["apple", "banana", "cherry"]):
            bst.insert(w, {i: 1})
            bt.insert(w, {i: 1})
        rows = time_queries({"BST": bst, "B-Tree": bt}, ["banana", "zzz"],
                            ["d0", "d1", "d2"], repeats=20)
        self.assertEqual([r["Term"] for r in rows], ["banana", "zzz"])
        hit, miss = rows
        self.assertTrue(hit["Found"] and hit["Results match"])
        self.assertEqual(hit["Documents (df)"], 1)
        self.assertFalse(miss["Found"])
        self.assertEqual(miss["BST retrieval (µs)"], 0.0)
        for label in ("BST", "B-Tree"):
            self.assertGreater(hit[f"{label} search (µs)"], 0)
            self.assertAlmostEqual(hit[f"{label} total (µs)"],
                                   hit[f"{label} search (µs)"] + hit[f"{label} retrieval (µs)"])
        self.assertIn(hit["Faster search"], ("BST", "B-Tree"))


# --------------------------------------------------------------------------
# 4. End-to-end: the real app, headless
# --------------------------------------------------------------------------

try:
    from streamlit.testing.v1 import AppTest
except ImportError:                                    # streamlit not installed
    AppTest = None


@unittest.skipIf(AppTest is None, "streamlit is not installed")
class TestAppEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=300).run()
        sample = [b for b in cls.at.button if "sample" in b.label.lower()]
        sample[0].click().run()
        # snapshot the default page before any test changes a widget
        cls.tabs = [t.label for t in cls.at.tabs]
        cls.exceptions = list(cls.at.exception)
        cls.errors = [e.value for e in cls.at.error]
        cls.infos = [i.value for i in cls.at.info]
        cls.timing = list(cls.at.session_state["pd_timing"])

    def test_tab_present_and_no_errors(self):
        self.assertIn("Part D - BST vs B-Tree", self.tabs)
        self.assertEqual(self.exceptions, [])
        self.assertEqual(self.errors, [])

    def test_timing_table_and_inferences_rendered(self):
        infos = self.infos
        self.assertTrue(any("Inference (timing)" in v for v in infos))
        self.assertTrue(any("BST's cost depends entirely on insertion order" in v for v in infos))
        timing = self.timing
        self.assertGreater(len(timing), 5)
        self.assertTrue(all(r["Results match"] for r in timing))

    def test_change_query_and_order(self):
        self.at.text_input(key="pd_query").input("elections").run()
        self.at.radio(key="pd_order").set_value("Random shuffle").run()
        self.at.text_area(key="pd_queries").input("election, football, zzzz").run()
        self.assertEqual(len(self.at.exception), 0, self.at.exception)
        terms = [r["Term"] for r in self.at.session_state["pd_timing"]]
        self.assertEqual(terms, ["election", "football", "zzzz"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
