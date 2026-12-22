"""SigLIP2 only understands lowercased text; the encoder must lowercase queries (no model needed)."""
from __future__ import annotations

from types import SimpleNamespace

from image_embedding.embedder import SiglipImageEmbedder


def test_embed_texts_lowercases():
    seen = []
    emb = SiglipImageEmbedder.__new__(SiglipImageEmbedder)
    emb.processor = lambda text, **kw: seen.extend(text) or {}
    emb.model = SimpleNamespace(get_text_features=None)
    emb._run = lambda inputs, fn: None
    emb.embed_texts(["Mount Fuji travel guide", "富士山"])
    assert seen == ["mount fuji travel guide", "富士山"]
