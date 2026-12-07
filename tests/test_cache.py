import time

import chromadb
import pytest

from implementation.cache import SemanticCache, get_cache_collection


@pytest.fixture
def cache():
    client = chromadb.EphemeralClient()
    col = get_cache_collection(client)
    yield SemanticCache(col)
    client.delete_collection(col.name)


def test_miss_on_empty(cache):
    assert cache.lookup([1.0, 0.0]) is None


def test_hit_for_similar_and_miss_for_different(cache):
    cache.store([1.0, 0.0], "q", "a", [{"page_content": "x", "metadata": {"source": "s"}}])
    answer, chunks = cache.lookup([0.99, 0.05])
    assert answer == "a" and chunks[0]["metadata"]["source"] == "s"
    assert cache.lookup([0.0, 1.0]) is None


def test_expired_entry_ignored(cache):
    cache.max_age = -1
    cache.store([1.0, 0.0], "q", "a", [])
    assert cache.lookup([1.0, 0.0]) is None


def test_clear(cache):
    cache.store([1.0, 0.0], "q", "a", [])
    cache.clear()
    assert cache.lookup([1.0, 0.0]) is None
