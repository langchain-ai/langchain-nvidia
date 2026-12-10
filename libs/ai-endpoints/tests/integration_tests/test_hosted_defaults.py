"""Exercise actual default selection; retired endpoints are release failures."""

import pytest
from langchain_core.documents import Document

from langchain_nvidia_ai_endpoints import (
    ChatNVIDIA,
    NVIDIAEmbeddings,
    NVIDIARerank,
)

pytestmark = pytest.mark.hosted_defaults


@pytest.mark.parametrize("client_type", [ChatNVIDIA, NVIDIAEmbeddings, NVIDIARerank])
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_hosted_default_first_call(
    client_type: type, asynchronous: bool, mode: dict
) -> None:
    if mode:
        pytest.skip("Hosted-default qualification does not apply to a custom NIM")
    client = client_type(usage_telemetry_enabled=False)
    if client_type is ChatNVIDIA:
        response = (
            await client.ainvoke("Reply with the word READY.")
            if asynchronous
            else client.invoke("Reply with the word READY.")
        )
        assert response.content
    elif client_type is NVIDIAEmbeddings:
        query = (
            await client.aembed_query("What accelerates parallel computation?")
            if asynchronous
            else client.embed_query("What accelerates parallel computation?")
        )
        documents = (
            await client.aembed_documents(["GPUs accelerate parallel computation."])
            if asynchronous
            else client.embed_documents(["GPUs accelerate parallel computation."])
        )
        assert query and len(documents) == 1 and len(documents[0]) == len(query)
    else:
        documents = [Document(page_content="GPUs accelerate parallel computation.")]
        result = (
            await client.acompress_documents(documents, "What does a GPU accelerate?")
            if asynchronous
            else client.compress_documents(documents, "What does a GPU accelerate?")
        )
        assert len(result) == 1
        assert result[0].page_content == documents[0].page_content
        assert isinstance(result[0].metadata["relevance_score"], (int, float))
