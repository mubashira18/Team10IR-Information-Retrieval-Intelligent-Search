"""
TEMPLATE for a teammate's part. Copy this file to `part_<letter>_<topic>.py`
(e.g. `part_d_trees.py`); files starting with "_" are ignored by the app.

Keep heavy logic in plain functions (or your own module) and keep `render`
for the Streamlit UI, so the logic is easy to test and reuse.
"""
import pandas as pd
import streamlit as st

TITLE = "Part X - My topic"      # tab label shown in the app


def render(ctx):
    """ctx: parts.AppContext with docs, tokens, index, opts and ir (ir_core)."""
    st.subheader("My topic")
    st.caption("One sentence telling the user what this tab shows and what to do.")

    # Example: use the shared inverted index and documents from Part A
    term = st.text_input("Look up a word", key="tmpl_term")   # give every widget a unique key
    if term:
        processed = ctx.preprocess(term)
        st.write("Processed form:", processed)
        rows = [(ctx.docs[d]["name"], tf) for t in processed
                for d, tf in ctx.index.postings.get(t, {}).items()]
        st.dataframe(pd.DataFrame(rows, columns=["Document", "tf"]), hide_index=True)

    # Always finish with your inference, the assignment requires it
    st.info("**Inference:** write what your results show here.")
