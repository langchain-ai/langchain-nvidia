"""Offline first-call regressions; hosted availability is checked separately."""

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.documents import Document
from requests_mock import Mocker

from langchain_nvidia_ai_endpoints import (
    ChatNVIDIA,
    NVIDIAEmbeddings,
    NVIDIARerank,
)

from .conftest import MockHTTP

DEFAULTS = [
    (ChatNVIDIA, "nvidia/nemotron-3.5-lightning-30b-a3b"),
    (NVIDIAEmbeddings, "nvidia/nemotron-3.5-embed-1b"),
    (NVIDIARerank, "nvidia/nemotron-3.5-rerank-1b"),
]


@pytest.mark.parametrize("client_type,model", DEFAULTS)
def test_hosted_defaults_have_reviewed_registry_routing(
    client_type: type, model: str
) -> None:
    client = client_type(api_key="BOGUS", usage_telemetry_enabled=False)
    assert client.model == model
    assert client._client.mdl_name == client._async_client.mdl_name == model
    assert client._client.model is not None
    assert client._client.model.client == client_type.__name__
    registry = json.loads(
        (
            Path(__file__).parents[2]
            / "langchain_nvidia_ai_endpoints/data/model_registry.json"
        ).read_text()
    )
    entry = next(row for row in registry["models"] if row["id"] == model)
    assert entry["provenance"]["hosted"]["state"] == "current"
    assert entry["provenance"]["hosted"]["url"].startswith("https://")
    assert not entry["model"].get("deprecated", False)


@pytest.mark.parametrize("client_type,model", DEFAULTS)
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.asyncio
async def test_first_call_without_model_uses_correct_route(
    requests_mock: Mocker,
    mock_http: MockHTTP,
    client_type: type,
    model: str,
    asynchronous: bool,
) -> None:
    response: dict[str, Any]
    if client_type is ChatNVIDIA:
        endpoint = "https://integrate.api.nvidia.com/v1/chat/completions"
        response = {"choices": [{"message": {"role": "assistant", "content": "Ready"}}]}
    elif client_type is NVIDIAEmbeddings:
        endpoint = "https://integrate.api.nvidia.com/v1/embeddings"
        response = {"data": [{"index": 0, "embedding": [0.1, 0.2]}]}
    else:
        endpoint = f"https://ai.api.nvidia.com/v1/retrieval/{model}/reranking"
        response = {"rankings": [{"index": 0, "logit": 4.2}]}
    requests_mock.post(endpoint, json=response)
    mock_http.set_post(json_body=response)
    client = client_type(api_key="BOGUS", usage_telemetry_enabled=False)
    if client_type is ChatNVIDIA:
        result = (
            await client.ainvoke("Hello") if asynchronous else client.invoke("Hello")
        )
        assert result.content == "Ready"
    elif client_type is NVIDIAEmbeddings:
        result = (
            await client.aembed_query("Hello")
            if asynchronous
            else client.embed_query("Hello")
        )
        assert result == [0.1, 0.2]
    else:
        documents = [Document(page_content="Hello")]
        result = (
            await client.acompress_documents(documents, "Hello")
            if asynchronous
            else client.compress_documents(documents, "Hello")
        )
        assert len(result) == 1
        assert result[0].metadata["relevance_score"] == 4.2
    if asynchronous:
        request = mock_http.history[-1]
        assert request.url == endpoint
        assert request.kwargs["json"]["model"] == model
    else:
        assert requests_mock.last_request is not None
        assert requests_mock.last_request.url == endpoint
        assert requests_mock.last_request.json()["model"] == model


@pytest.mark.parametrize("client_type,model", DEFAULTS)
def test_custom_deployment_still_discovers_its_model(
    client_type: type, model: str
) -> None:
    with pytest.warns(UserWarning):
        client = client_type(
            base_url="http://localhost:8000/v1",
            api_key="BOGUS",
            usage_telemetry_enabled=False,
        )
    assert client.model == "mock-model"
    assert client.model != model
    assert client._client.infer_path.startswith("{base_url}")


@pytest.mark.parametrize(
    "client_type,model",
    [
        (ChatNVIDIA, "nvidia/nemotron-3-nano-30b-a3b"),
        (NVIDIAEmbeddings, "nvidia/llama-nemotron-embed-1b-v2"),
        (NVIDIARerank, "nvidia/llama-nemotron-rerank-1b-v2"),
    ],
)
def test_explicit_model_is_not_replaced_by_hosted_default(
    client_type: type, model: str
) -> None:
    client = client_type(model=model, api_key="BOGUS", usage_telemetry_enabled=False)
    assert client.model == model
    assert client._client.mdl_name == client._async_client.mdl_name == model
