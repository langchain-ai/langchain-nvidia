"""Execute the quickstart snippets without credentials, GPUs, or network calls."""

from pathlib import Path
from typing import Any

import pytest
from requests_mock import Mocker

ROOT = Path(__file__).resolve().parents[4]
PACKAGE = ROOT / "libs/ai-endpoints"
CHAT_ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"
EMBED_ENDPOINT = "https://integrate.api.nvidia.com/v1/embeddings"
RERANK_ENDPOINT = (
    "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-1b/reranking"
)
CHAT_REPLY = {"choices": [{"message": {"role": "assistant", "content": "Ready"}}]}
EMBED_REPLY = {"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]}
RERANK_REPLY = {"rankings": [{"index": 0, "logit": 4.2}]}


def _example(document: Path, heading: str) -> str:
    section = document.read_text().split(f"## {heading}\n", 1)[1]
    section = section.split("\n## ", 1)[0]
    return section.split("```python\n", 1)[1].split("```", 1)[0]


@pytest.fixture(autouse=True)
def example_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "BOGUS")
    monkeypatch.setenv("NVIDIA_USAGE_TELEMETRY_ENABLED", "false")
    monkeypatch.delenv("NVIDIA_BASE_URL", raising=False)


@pytest.mark.parametrize("document", [ROOT / "README.md", PACKAGE / "README.md"])
def test_hosted_chat_quickstart(document: Path, requests_mock: Mocker) -> None:
    requests_mock.post(CHAT_ENDPOINT, json=CHAT_REPLY)
    exec(compile(_example(document, "Quickstart"), str(document), "exec"), {})
    assert requests_mock.last_request is not None
    assert requests_mock.last_request.url == CHAT_ENDPOINT
    assert (
        requests_mock.last_request.json()["model"]
        == "nvidia/nemotron-3.5-lightning-30b-a3b"
    )


def test_hosted_embeddings_and_reranking(requests_mock: Mocker) -> None:
    requests_mock.post(EMBED_ENDPOINT, json=EMBED_REPLY)
    requests_mock.post(RERANK_ENDPOINT, json=RERANK_REPLY)
    document = PACKAGE / "README.md"
    exec(
        compile(_example(document, "Embeddings and Reranking"), str(document), "exec"),
        {},
    )
    posts = [
        request for request in requests_mock.request_history if request.method == "POST"
    ]
    assert [request.url for request in posts] == [
        EMBED_ENDPOINT,
        EMBED_ENDPOINT,
        RERANK_ENDPOINT,
    ]
    assert [request.json()["model"] for request in posts] == [
        "nvidia/nemotron-3.5-embed-1b",
        "nvidia/nemotron-3.5-embed-1b",
        "nvidia/nemotron-3.5-rerank-1b",
    ]
    assert [request.json()["input_type"] for request in posts[:2]] == [
        "query",
        "passage",
    ]


def test_self_hosted_examples_use_served_models(
    requests_mock: Mocker, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NVIDIA_API_KEY")
    targets = [
        ("8000", "served-chat", "chat/completions", CHAT_REPLY),
        ("8080", "served-embedding", "embeddings", EMBED_REPLY),
        ("2016", "served-rerank", "ranking", RERANK_REPLY),
    ]
    for port, model, route, reply in targets:
        base = f"http://localhost:{port}/v1"
        requests_mock.get(f"{base}/models", json={"data": [{"id": model}]})
        requests_mock.post(f"{base}/{route}", json=reply)
    document = PACKAGE / "README.md"
    namespace: dict[str, Any] = {}
    with pytest.warns(UserWarning):
        exec(
            compile(
                _example(document, "Self-host with NVIDIA NIM Microservices"),
                str(document),
                "exec",
            ),
            namespace,
        )
    assert [namespace[name].model for name in ["llm", "embedder", "ranker"]] == [
        model for _, model, _, _ in targets
    ]
    posts = [
        request for request in requests_mock.request_history if request.method == "POST"
    ]
    assert [request.url for request in posts] == [
        f"http://localhost:{port}/v1/{route}" for port, _, route, _ in targets
    ]
    assert all(
        "BOGUS" not in request.headers.get("Authorization", "") for request in posts
    )
