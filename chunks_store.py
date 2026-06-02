from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Load PDF
pdf_path = "documents/smote.pdf"

reader = PdfReader(pdf_path)

# Text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# Store all chunks with metadata
documents = []

for page_num, page in enumerate(reader.pages, start=1):

    page_text = page.extract_text()

    if page_text:

        chunks = splitter.split_text(page_text)

        for chunk in chunks:

            documents.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "page": page_num,
                        "source": pdf_path
                    }
                )
            )

print(f"Total chunks created: {len(documents)}")

# Embedding model
embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

# Create ChromaDB
db = Chroma.from_documents(
    documents=documents,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print("Stored successfully in ChromaDB!")