"""Tests for retrieval helpers in app.py."""

import sys
from unittest.mock import MagicMock, patch


def _import_app():
    sys.modules.pop("app", None)
    with patch("chromadb.PersistentClient", return_value=MagicMock()):
        import app
    return app


def _seg(doc_id, indexes, total):
    chunks = [{"meta": {"doc_id": doc_id, "chunk_index": i, "total_chunks": total}} for i in indexes]
    return {"chunks": chunks, "text": " ".join(f"c{i}" for i in indexes)}


def test_expand_with_neighbors_adds_chunk_before_and_after():
    app = _import_app()
    store = {f"d#chunk:{i}": f"c{i}" for i in range(10)}
    app.collection.get.side_effect = lambda ids, include: {
        "ids": [i for i in ids if i in store],
        "documents": [store[i] for i in ids if i in store],
    }

    segs = app.expand_with_neighbors([_seg("d", [3, 4], 10), _seg("d", [0], 10), _seg("d", [9], 10)])

    assert segs[0]["text"] == "c2\n\nc3 c4\n\nc5"
    assert segs[1]["text"] == "c0\n\nc1"   # first chunk: nothing before
    assert segs[2]["text"] == "c8\n\nc9"   # last chunk: nothing after


def test_expand_with_neighbors_keeps_segments_on_store_error():
    app = _import_app()
    app.collection.get.side_effect = RuntimeError("boom")

    segs = app.expand_with_neighbors([_seg("d", [3], 10)])

    assert segs[0]["text"] == "c3"
