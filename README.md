# 🦜️🔗 LangChain NVIDIA

## Packages

This repository contains packages with NVIDIA integrations with LangChain:
- [langchain-nvidia-ai-endpoints](https://pypi.org/project/langchain-nvidia-ai-endpoints/) integrates [NVIDIA AI Foundation Models and Endpoints](https://www.nvidia.com/en-us/ai-data-science/foundation-models/), including [Nemotron](https://www.nvidia.com/en-us/ai-data-science/foundation-models/nemotron/), NVIDIA's open model family built for agentic AI.
- [langchain-nvidia-trt](https://pypi.org/project/langchain-nvidia-trt/) implements integrations of NVIDIA [TensorRT](https://developer.nvidia.com/tensorrt) models.
- [langchain-nvidia-langgraph](./libs/langgraph/) provides NVIDIA-optimized LangGraph execution with parallel and speculative execution strategies.
- [langchain-nvidia-openshell](./libs/openshell/) connects [NVIDIA OpenShell](https://github.com/NVIDIA/OpenShell) sandboxes to LangChain Deep Agents.
- [langchain-nvidia-switchyard](./libs/switchyard/) routes LangChain and Deep Agent model calls through NVIDIA Switchyard's `libsy` algorithms.

## Quickstart

For hosted chat, use Python 3.10+ and an API key from the
[NVIDIA API Catalog](https://build.nvidia.com/). Load your key from your secret
store or replace the placeholder below. Never commit a real API key.

```bash
python -m pip install --upgrade "langchain-nvidia-ai-endpoints>=1.5.1"
unset NVIDIA_BASE_URL
export NVIDIA_API_KEY="nvapi-..."
```

```python
from langchain_nvidia_ai_endpoints import ChatNVIDIA

llm = ChatNVIDIA(model="nvidia/nemotron-3.5-lightning-30b-a3b")
print(llm.invoke("Explain what a GPU does in one sentence.").content)
```

The examples target version 1.5.1 or newer. The package README includes
[embeddings and reranking](./libs/ai-endpoints/README.md#embeddings-and-reranking),
[self-hosted NIM setup](./libs/ai-endpoints/README.md#self-host-with-nvidia-nim-microservices),
and [streaming and async calls](./libs/ai-endpoints/README.md#use-stream-batch-and-async).
For complete tool-calling and retrieval examples, see the
[adoption guide](./libs/ai-endpoints/docs/adoption_guide.md).

> [!TIP]
> For developing, debugging, and deploying AI agents and LLM applications, see [LangSmith](https://docs.langchain.com/langsmith/home).
> 
## Testing

### Cookbooks

See the notebooks in the [cookbook](./cookbook) directory for examples of using `ChatNVIDIA` and `NVIDIAEmbeddings` with LangGraph for agentic RAG and tool-calling agents.

### Studio

See the [studio](./studio) directory to test the agentic RAG workflow in LangGraph Studio.

Simply load the `studio` directory in [LangGraph Studio](https://github.com/langchain-ai/langgraph-studio?tab=readme-ov-file#download) and click the "Run" button with an input question.

This will run agentic RAG where it first reflects on the question to decide whether to use web search or vectorstore retrieval. It also grades retrieved documents as well as generated answers.

![Screenshot 2024-12-04 at 11 19 54 AM](https://github.com/user-attachments/assets/736544ff-6597-4eb4-89d1-e1e5863baad4)
