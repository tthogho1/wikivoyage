"""MODELS_MMAP parsing (no torch import here: importing torch after Milvus Lite's faiss aborts the process)."""
import pytest

from image_embedding.embedder import models_mmap


@pytest.mark.parametrize("value,expected", [
    (None, True), ("true", True), ("1", True), ("", True),
    ("false", False), ("FALSE", False), ("0", False), ("no", False), (" off ", False),
])
def test_models_mmap(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("MODELS_MMAP", raising=False)
    else:
        monkeypatch.setenv("MODELS_MMAP", value)
    assert models_mmap() is expected
