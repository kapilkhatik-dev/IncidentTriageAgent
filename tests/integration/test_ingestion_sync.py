"""Index sync checks for removed runbooks and readiness drift."""

from unittest.mock import MagicMock, patch
from pathlib import Path

import chromadb
from langchain_core.embeddings import Embeddings

from src.ingestion.loader import index_status, ingest_runbooks


class TinyEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[float(len(text) % 11 + 1), 1.0, 0.5] for text in texts]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def test_ingestion_prunes_stale_chunks_and_detects_corpus_change(test_settings):
    runbook = test_settings.runbooks_dir + "/compute-crashloop.md"
    path = Path(runbook)
    path.write_text("# CrashLoop\n\n## Tags\n`family: compute`\n\n## Diagnostic Steps\nCheck logs.", encoding="utf-8")

    store = MagicMock()
    store.get.return_value = {"ids": ["compute-crashloop__crashloop", "old__section"]}
    with patch("src.ingestion.loader.get_embedding_provider"), patch("src.ingestion.loader.Chroma", return_value=store):
        stats = ingest_runbooks(test_settings)

    assert stats.chunks_deleted == 1
    store.delete.assert_called_once_with(ids=["old__section"])

    collection = MagicMock()
    collection.count.return_value = stats.chunks_upserted
    client = MagicMock()
    client.get_collection.return_value = collection
    with patch("src.ingestion.loader.chromadb.PersistentClient", return_value=client):
        assert index_status(test_settings)[0] is True
        path.write_text(path.read_text(encoding="utf-8") + "\nNew guidance.", encoding="utf-8")
        ready, reason, _ = index_status(test_settings)
    assert ready is False
    assert "changed" in reason


def test_real_chroma_sync_removes_deleted_runbook(test_settings):
    runbooks = Path(test_settings.runbooks_dir)
    first = runbooks / "first.md"
    second = runbooks / "second.md"
    first.write_text("# First\n\n## Diagnostic Steps\nCheck logs.", encoding="utf-8")
    second.write_text("# Second\n\n## Diagnostic Steps\nCheck metrics.", encoding="utf-8")

    with patch("src.ingestion.loader.get_embedding_provider", return_value=TinyEmbeddings()):
        before = ingest_runbooks(test_settings)
        second.unlink()
        after = ingest_runbooks(test_settings)

    collection = chromadb.PersistentClient(path=test_settings.chroma_persist_dir).get_collection(
        test_settings.chroma_collection_name
    )
    assert after.chunks_deleted > 0
    assert collection.count() == after.chunks_upserted < before.chunks_upserted
    assert index_status(test_settings)[0] is True
