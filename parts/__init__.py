"""
Plug-in tabs for the other parts of the assignment (B, C, D, E, G).

HOW TO ADD YOUR PART (teammates)
--------------------------------
1. Copy `_template.py` to a new file whose name starts with `part_`,
   e.g. `part_c_phrase_queries.py`. Files are shown in alphabetical order.
2. Set TITLE (tab label) and write your UI inside `render(ctx)`.
3. Run `streamlit run app.py` - your tab appears automatically. You do not
   need to edit app.py.

`ctx` (an AppContext, below) gives you everything Part A already computed,
so you never re-read files or rebuild the inverted index yourself.
"""
import importlib
import pkgutil
import traceback
from dataclasses import dataclass, field


@dataclass
class AppContext:
    docs: list            # [{"name", "type", "text"}], index in this list = doc_id
    tokens: dict          # doc_id -> list of processed tokens (current sidebar settings)
    index: object         # ir_core.InvertedIndex built from `tokens`
    opts: object          # ir_core.PreprocOptions chosen in the sidebar
    ir: object            # the ir_core module (tokenize, preprocess, search_* ...)
    extra: dict = field(default_factory=dict)

    @property
    def texts(self):
        return [d["text"] for d in self.docs]

    @property
    def names(self):
        return [d["name"] for d in self.docs]

    def preprocess(self, text, opts=None):
        """Run the pipeline on any text (defaults to the sidebar settings)."""
        return self.ir.preprocess(text, opts or self.opts)

    def tokens_with(self, opts):
        """Processed tokens for every document under different options,
        e.g. ctx.tokens_with(ctx.ir.PreprocOptions(normalize="lemma"))."""
        return {i: self.ir.preprocess(t, opts) for i, t in enumerate(self.texts)}


def discover():
    """Return a list of (module_name, module) for every parts/part_*.py file.
    A part that fails to import is returned with the error so the app can
    show it instead of crashing."""
    found = []
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        if not info.name.startswith("part_"):
            continue
        try:
            mod = importlib.import_module(f"{__name__}.{info.name}")
            found.append((info.name, mod, None))
        except Exception:
            found.append((info.name, None, traceback.format_exc()))
    return found
