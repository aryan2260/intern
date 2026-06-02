from langchain_ollama import OllamaEmbeddings
from langchain_ollama import ChatOllama
from langchain_chroma import Chroma

# Embeddings
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Vector DB
db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

# LLM
llm = ChatOllama(
    model="gemma3:4b"
)

query = input("Ask a question: ")

# Retrieve chunks
results = db.similarity_search_with_score(
    query,
    k=3
)

# Build context
context_parts = []
sources = []

for doc, score in results:

    page = doc.metadata.get("page")

    context_parts.append(doc.page_content)

    sources.append(f"Page {page}")

context = "\n\n".join(context_parts)

prompt = f"""
You are answering questions from a PDF document.

Use ONLY the provided context.

If the answer is not present in the context,
say: "I could not find that information in the document."

Context:
{context}

Question:
{query}

Provide a concise answer.
"""

response = llm.invoke(prompt)

print("\nAnswer:\n")
print(response.content)

print("\nSources:")
for source in sorted(set(sources)):
    print(source)