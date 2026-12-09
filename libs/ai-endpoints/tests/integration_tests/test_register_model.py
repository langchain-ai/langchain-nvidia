import warnings
from typing import Any

import pytest

from langchain_nvidia_ai_endpoints import (
    ChatNVIDIA,
    NVIDIAEmbeddings,
    NVIDIARerank,
    register_model,
)
from langchain_nvidia_ai_endpoints._statics import MODEL_TABLE
from tests.integration_tests.smoke_models import (
    SMOKE_CHAT_MODEL,
    SMOKE_EMBEDDING_MODEL,
    SMOKE_RERANKING_MODEL,
)


@pytest.mark.hosted_defaults
@pytest.mark.parametrize(
    "client, id, endpoint",
    [
        (
            ChatNVIDIA,
            SMOKE_CHAT_MODEL,
            "https://integrate.api.nvidia.com/v1/chat/completions",
        ),
        (
            NVIDIAEmbeddings,
            SMOKE_EMBEDDING_MODEL,
            "https://integrate.api.nvidia.com/v1/embeddings",
        ),
        (
            NVIDIARerank,
            SMOKE_RERANKING_MODEL,
            f"https://ai.api.nvidia.com/v1/retrieval/{SMOKE_RERANKING_MODEL}/reranking",
        ),
    ],
)
def test_registered_model_functional(
    client: type, id: str, endpoint: str, contact_service: Any, mode: dict
) -> None:
    if mode:
        pytest.skip("Hosted endpoint registration does not apply to a custom NIM")
    original = MODEL_TABLE[id]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", r".*is already registered.*")
        register_model(original.model_copy(update={"endpoint": endpoint}))
        try:
            contact_service(client(model=id, usage_telemetry_enabled=False))
        finally:
            MODEL_TABLE[id] = original
