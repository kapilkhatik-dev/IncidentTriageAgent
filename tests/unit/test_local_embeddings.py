"""Local ONNX embedding adapter contract without a model download."""

from src.config.settings import Settings
from src.providers.embeddings import get_embedding_provider


def test_chroma_onnx_adapter_returns_plain_float_vectors(monkeypatch):
    import chromadb.utils.embedding_functions as embedding_functions

    class FakeModel:
        def __call__(self, texts):
            return [[float(len(text)), 1.0] for text in texts]

    monkeypatch.setattr(embedding_functions, "ONNXMiniLM_L6_V2", FakeModel)
    settings = Settings(embedding_provider="chroma_onnx", llm_provider="ollama")
    provider = get_embedding_provider(settings)
    assert provider.embed_documents(["one", "longer"]) == [[3.0, 1.0], [6.0, 1.0]]
    assert provider.embed_query("query") == [5.0, 1.0]
    assert settings.active_embedding_model == "all-MiniLM-L6-v2"
