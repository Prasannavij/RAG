"""Per-document RAG workspaces: upload -> configure -> build index -> chat.

Each uploaded document gets its own folder under data/workspaces/<id>/ and its
own Chroma collection, and records the exact settings used to build it.
This lives beside the original single-collection pipeline and does not change it.
"""
