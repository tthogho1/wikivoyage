"""RETRIEVAL_API_TOKEN guards /search. The lifespan does not run here (no `with TestClient`), so a request
that passes the check gets 503 "not ready" instead of loading the models."""
import pytest
from fastapi.testclient import TestClient

from article_db import api


@pytest.fixture
def client():
    return TestClient(api.app)


def test_no_token_configured_means_no_check(client, monkeypatch):
    monkeypatch.delenv("RETRIEVAL_API_TOKEN", raising=False)
    assert client.post("/search", data={"text": "x"}).status_code == 503


@pytest.mark.parametrize("header", [None, "Bearer wrong", "Basic s3cret", "s3cret"])
def test_missing_or_wrong_token_is_rejected(client, monkeypatch, header):
    monkeypatch.setenv("RETRIEVAL_API_TOKEN", "s3cret")
    headers = {"Authorization": header} if header else {}
    r = client.post("/search", data={"text": "x"}, headers=headers)
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"


def test_right_token_passes(client, monkeypatch):
    monkeypatch.setenv("RETRIEVAL_API_TOKEN", "s3cret")
    r = client.post("/search", data={"text": "x"}, headers={"Authorization": "bearer s3cret"})
    assert r.status_code == 503


def test_health_needs_no_token(client, monkeypatch):
    monkeypatch.setenv("RETRIEVAL_API_TOKEN", "s3cret")
    assert client.get("/health").status_code == 503  # not ready, but not 401
