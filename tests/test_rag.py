from types import SimpleNamespace

import numpy as np
import pytest

import rag


DOCS = [
    {"id": "lights", "title": "Light conditions", "url": "", "content": "Darkness and street lighting conditions."},
    {"id": "weather", "title": "Weather", "url": "", "content": "Rain and adverse weather conditions."},
]


def test_retrieval_prefers_nvidia_embeddings(monkeypatch):
    providers = []

    def fake_index(documents, token, provider, model):
        providers.append(provider)
        return np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    def fake_embed(texts, token, input_type, model):
        assert input_type == "query"
        return np.asarray([[1.0, 0.0]], dtype=np.float32)

    monkeypatch.setattr(rag, "load_documents", lambda: DOCS)
    monkeypatch.setattr(rag, "_load_or_build_index", fake_index)
    monkeypatch.setattr(rag, "_nvidia_embed", fake_embed)
    monkeypatch.setattr(rag, "_hf_embed", lambda *args: pytest.fail("Hugging Face should not be used"))

    results = rag.retrieve("darkness", "nvidia-key", "hf-key", top_k=1)

    assert providers == ["nvidia"]
    assert results[0]["id"] == "lights"


def test_retrieval_falls_back_to_huggingface_embeddings(monkeypatch):
    providers = []

    def fake_index(documents, token, provider, model):
        providers.append(provider)
        if provider == "nvidia":
            raise RuntimeError("NVIDIA unavailable")
        return np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    monkeypatch.setattr(rag, "load_documents", lambda: DOCS)
    monkeypatch.setattr(rag, "_load_or_build_index", fake_index)
    monkeypatch.setattr(
        rag,
        "_hf_embed",
        lambda *args: np.asarray([[0.0, 1.0]], dtype=np.float32),
    )

    results = rag.retrieve("rain", "nvidia-key", "hf-key", top_k=1)

    assert providers == ["nvidia", "huggingface"]
    assert results[0]["id"] == "weather"


def test_retrieval_uses_local_keyword_search_if_both_embeddings_fail(monkeypatch):
    monkeypatch.setattr(rag, "load_documents", lambda: DOCS)
    monkeypatch.setattr(
        rag,
        "_load_or_build_index",
        lambda *args: (_ for _ in ()).throw(RuntimeError("provider unavailable")),
    )

    results = rag.retrieve("street lighting", "nvidia-key", "hf-key", top_k=1)

    assert results[0]["id"] == "lights"


def test_answer_generation_uses_nvidia_first(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda *args, **kwargs: DOCS[:1])
    monkeypatch.setattr(rag, "_nvidia_chat", lambda *args: "NVIDIA answer")
    monkeypatch.setattr(rag, "InferenceClient", lambda **kwargs: pytest.fail("Hugging Face should not be used"))

    answer, sources, provider = rag.answer_question(
        "What does darkness mean?", "Current dashboard", token="hf-key", nvidia_token="nvidia-key"
    )

    assert answer == "NVIDIA answer"
    assert sources == DOCS[:1]
    assert provider == "NVIDIA NIM"


def test_answer_generation_falls_back_to_huggingface(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda *args, **kwargs: DOCS[:1])
    monkeypatch.setattr(
        rag,
        "_nvidia_chat",
        lambda *args: (_ for _ in ()).throw(RuntimeError("NVIDIA unavailable")),
    )

    class FakeInferenceClient:
        def __init__(self, **kwargs):
            pass

        def chat_completion(self, **kwargs):
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Hugging Face answer"))]
            )

    monkeypatch.setattr(rag, "InferenceClient", FakeInferenceClient)

    answer, _, provider = rag.answer_question(
        "What does darkness mean?", "Current dashboard", token="hf-key", nvidia_token="nvidia-key"
    )

    assert answer == "Hugging Face answer"
    assert provider == "Hugging Face"


def test_answer_generation_errors_when_no_provider_succeeds(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda *args, **kwargs: DOCS[:1])
    monkeypatch.setattr(
        rag,
        "_nvidia_chat",
        lambda *args: (_ for _ in ()).throw(RuntimeError("NVIDIA unavailable")),
    )
    monkeypatch.setattr(rag, "InferenceClient", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("HF unavailable")))

    with pytest.raises(RuntimeError, match="Both NVIDIA and Hugging Face inference failed"):
        rag.answer_question("Question", "Context", token="hf-key", nvidia_token="nvidia-key")
