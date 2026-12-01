"""
Part D - dictionary data structures: Binary Search Tree vs B-Tree.

Plain Python (no Streamlit) so the logic can be tested on its own.
Both trees store term -> value (the value is the term's postings) and count
the work each lookup does:
  * comparisons    - three-way key comparisons (term < / == / > key)
  * nodes_visited  - nodes touched on the way down (for a B-Tree on disk,
                     each node would be one disk block read)

Everything is iterative, so a degenerate BST (built from sorted terms, where
the height equals the number of terms) does not hit Python's recursion limit.
"""
from collections import deque


class SearchResult:
    __slots__ = ("found", "value", "comparisons", "nodes_visited", "path")

    def __init__(self, found, value, comparisons, nodes_visited, path):
        self.found = found
        self.value = value
        self.comparisons = comparisons
        self.nodes_visited = nodes_visited
        self.path = path              # keys examined, in order


# --------------------------------------------------------------------------
# Binary Search Tree (unbalanced)
# --------------------------------------------------------------------------

class _BSTNode:
    __slots__ = ("key", "value", "left", "right")

    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.left = None
        self.right = None


class BST:
    def __init__(self):
        self.root = None
        self.size = 0

    def insert(self, key, value=None):
        if self.root is None:
            self.root = _BSTNode(key, value)
            self.size = 1
            return
        node = self.root
        while True:
            if key == node.key:
                node.value = value
                return
            if key < node.key:
                if node.left is None:
                    node.left = _BSTNode(key, value)
                    break
                node = node.left
            else:
                if node.right is None:
                    node.right = _BSTNode(key, value)
                    break
                node = node.right
        self.size += 1

    def search(self, key):
        node, comps, path = self.root, 0, []
        while node is not None:
            comps += 1
            path.append(node.key)
            if key == node.key:
                return SearchResult(True, node.value, comps, comps, path)
            node = node.left if key < node.key else node.right
        return SearchResult(False, None, comps, comps, path)

    def prefix_search(self, prefix):
        """All keys starting with `prefix`, in sorted order, plus nodes visited.
        Subtrees that cannot hold a match are skipped."""
        out, visited, stack, node = [], 0, [], self.root
        while stack or node is not None:
            while node is not None:
                visited += 1
                stack.append(node)
                # left subtree only holds smaller keys: skip it if this key
                # is already below the prefix range
                node = node.left if node.key >= prefix else None
            node = stack.pop()
            if node.key.startswith(prefix):
                out.append(node.key)
            elif node.key > prefix:
                break                       # past the prefix range
            node = node.right
        return out, visited

    def height(self):
        """Number of levels (empty tree = 0, single node = 1)."""
        if self.root is None:
            return 0
        h, level = 0, [self.root]
        while level:
            h += 1
            level = [c for n in level for c in (n.left, n.right) if c is not None]
        return h

    def node_count(self):
        return self.size


# --------------------------------------------------------------------------
# B-Tree (CLRS, minimum degree t: each node holds t-1 .. 2t-1 keys)
# --------------------------------------------------------------------------

class _BTreeNode:
    __slots__ = ("keys", "values", "children")

    def __init__(self):
        self.keys = []
        self.values = []
        self.children = []

    @property
    def leaf(self):
        return not self.children


class BTree:
    def __init__(self, t=3):
        if t < 2:
            raise ValueError("B-Tree minimum degree t must be >= 2")
        self.t = t
        self.root = _BTreeNode()
        self.size = 0

    # -- search ------------------------------------------------------------
    def _find_in_node(self, node, key):
        """Binary search inside one node. Returns (index, found, comps, probed)."""
        lo, hi, comps, probed = 0, len(node.keys) - 1, 0, []
        while lo <= hi:
            mid = (lo + hi) // 2
            comps += 1
            probed.append(node.keys[mid])
            if key == node.keys[mid]:
                return mid, True, comps, probed
            if key < node.keys[mid]:
                hi = mid - 1
            else:
                lo = mid + 1
        return lo, False, comps, probed

    def search(self, key):
        node, comps, visited, path = self.root, 0, 0, []
        while True:
            visited += 1
            i, found, c, probed = self._find_in_node(node, key)
            comps += c
            path.extend(probed)
            if found:
                return SearchResult(True, node.values[i], comps, visited, path)
            if node.leaf:
                return SearchResult(False, None, comps, visited, path)
            node = node.children[i]

    def prefix_search(self, prefix):
        """All keys starting with `prefix`, in sorted order, plus nodes visited.
        Recursion is safe here: a B-Tree's height is only O(log_t n)."""
        out, visited = [], [0]

        def walk(node):                    # returns True once past the range
            visited[0] += 1
            i = self._find_in_node(node, prefix)[0]
            for j in range(i, len(node.keys) + 1):
                if not node.leaf and walk(node.children[j]):
                    return True
                if j < len(node.keys):
                    k = node.keys[j]
                    if k.startswith(prefix):
                        out.append(k)
                    elif k > prefix:
                        return True
            return False

        if self.root.keys:
            walk(self.root)
        return out, visited[0]

    # -- insert ------------------------------------------------------------
    def insert(self, key, value=None):
        root = self.root
        if len(root.keys) == 2 * self.t - 1:
            new_root = _BTreeNode()
            new_root.children.append(root)
            self._split_child(new_root, 0)
            self.root = new_root
        self._insert_nonfull(self.root, key, value)

    def _split_child(self, parent, i):
        t = self.t
        full = parent.children[i]
        right = _BTreeNode()
        mid_key, mid_val = full.keys[t - 1], full.values[t - 1]
        right.keys, full.keys = full.keys[t:], full.keys[:t - 1]
        right.values, full.values = full.values[t:], full.values[:t - 1]
        if not full.leaf:
            right.children, full.children = full.children[t:], full.children[:t]
        parent.keys.insert(i, mid_key)
        parent.values.insert(i, mid_val)
        parent.children.insert(i + 1, right)

    def _insert_nonfull(self, node, key, value):
        while True:
            i, found, _, _ = self._find_in_node(node, key)
            if found:
                node.values[i] = value
                return
            if node.leaf:
                node.keys.insert(i, key)
                node.values.insert(i, value)
                self.size += 1
                return
            if len(node.children[i].keys) == 2 * self.t - 1:
                self._split_child(node, i)
                if key == node.keys[i]:
                    node.values[i] = value
                    return
                if key > node.keys[i]:
                    i += 1
            node = node.children[i]

    # -- stats -------------------------------------------------------------
    def height(self):
        if not self.root.keys:
            return 0
        h, node = 1, self.root
        while not node.leaf:
            node = node.children[0]
            h += 1
        return h

    def node_count(self):
        count, q = 0, deque([self.root])
        while q:
            n = q.popleft()
            count += 1
            q.extend(n.children)
        return count

    def levels(self, max_levels=3, max_nodes=8):
        """First few levels as lists of key-lists, for display."""
        out, level = [], [self.root]
        while level and len(out) < max_levels:
            out.append([n.keys for n in level[:max_nodes]])
            level = [c for n in level for c in n.children]
        return out
