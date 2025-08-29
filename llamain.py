import os
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
)
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama

OLLAMA_HOST = "100.104.67.104"
OLLAMA_PORT = "11434"
OLLAMA_BASE_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}"

llm = Ollama(
    model="gemma3:12b",
    base_url=OLLAMA_BASE_URL,
    request_timeout=120.0
)

embed_model = OllamaEmbedding(
    model_name="bge-m3:latest",
    base_url=OLLAMA_BASE_URL
)

Settings.llm = llm
Settings.embed_model = embed_model

print("LlamaIndex configured to use Ollama.")
print(f"   - LLM (Generation): {llm.model}")
print(f"   - Embedding Model: {embed_model.model_name}\n")


if not os.path.exists("data"):
    print("Error: 'data' directory not found.")
    print("   Please create a 'data' directory and add a text file to it.")
else:
    # Load documents from the 'data' directory
    print("Loading documents from the './data' directory...")
    documents = SimpleDirectoryReader("data").load_data()
    print(f"   - Found {len(documents)} document(s).\n")

    print("Creating index... This may take a moment.")
    index = VectorStoreIndex.from_documents(documents)
    print("   - Index created successfully!\n")


    query_engine = index.as_query_engine()

    query = "YOUR QUERY"
    print(f"Query: {query}\n")

    print("Generating response...")
    response = query_engine.query(query)

    print("\nResponse:")
    print(response)