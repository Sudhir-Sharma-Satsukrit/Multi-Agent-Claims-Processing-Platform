import json
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


file_path = "../datasets/policy_number_2001.pdf"

loader = PyPDFLoader(file_path)
docs = loader.load()


splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = splitter.split_documents(docs)

print(f"Total chunks: {len(chunks)}")


json_output = {
    "file_name": Path(file_path).name,
    "total_chunks": len(chunks),
    "chunks": [
        {
            "chunk_id": i + 1,
            "page": chunk.metadata.get("page", 0) + 1,
            "content": chunk.page_content
        }
        for i, chunk in enumerate(chunks)
    ]
}



with open("policy_output.json", "w", encoding="utf-8") as f:
    json.dump(json_output, f, indent=4, ensure_ascii=False)

#print(json.dumps(json_output, indent=4, ensure_ascii=False))

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    collection_name="insurance_policies",
    persist_directory="./chroma_db"
)

print("Embeddings successfully stored in ChromaDB!")


query = "What is the policy coverage?"

results = vector_store.similarity_search(
    query=query,
    k=3
)


for i, doc in enumerate(results, start=1):
    print(f"\nResult {i}")
    print(f"Page: {doc.metadata.get('page', 0) + 1}")
    print(f"Content: {doc.page_content}")