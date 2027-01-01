import json
from pathlib import Path
from pprint import pprint
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from typing import TypedDict
from config import OPENAI_API_KEY, MODEL_NAME   
from huggingface_hub import login
from config import INSURANCE_RAG_TOKEN
from groq import Groq
import logging
import os
logging.getLogger("pypdf").setLevel(logging.ERROR)



folder_path = "../datasets"

def indexing(folder_path):

    loader = DirectoryLoader(
        path = folder_path,
        glob='*.pdf',
        loader_cls=PyPDFLoader
    )
    documents = list(loader.lazy_load())
    total_pdf = len(set(doc.metadata["source"] for doc in documents))
    total_pages = len(documents)
    total_docs = f"Total number of insurance policy  {total_pdf} and Total number of pages {total_pages}"
    print(total_docs)

    splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    print(f"Total chunks: {len(chunks)}")




    # json_output = {
    #     "file_name": "policy_number_2001.pdf",
    #     "total_chunks": len(chunks),
    #     "chunks": [
    #         {
    #             "chunk_id": i + 1,
    #             "page": chunk.metadata.get("page", 0) + 1,
    #             "content": chunk.page_content
    #         }
    #         for i, chunk in enumerate(chunks)
    #     ]
    # }


    # print(json.dumps(json_output, indent=4, ensure_ascii=False))

    # with open("policy_output.json", "w", encoding="utf-8") as f:
    #     json.dump(json_output, f, indent=4, ensure_ascii=False)



#################################################################################################

    embedding_model = OpenAIEmbeddings( model="text-embedding-3-small", api_key=OPENAI_API_KEY)
    vector_store = Chroma(
        collection_name="insurance_policies",
        embedding_function=embedding_model,
        persist_directory="./chroma_db"
    )
    if vector_store._collection.count() == 0:

        vector_store.add_documents(chunks)

        print("Documents embedded and stored.")

    else:
        print("Existing embeddings found.")

    # results = vector_store.get( include=["documents", "embeddings", "metadatas"])
    # for i, (doc, embedding) in enumerate(
    # zip(results["documents"], results["embeddings"])):
    #     print(f"\nDocument {i+1}: {doc[:200]}")
    #     print(f"Embedding: {embedding}")
    #     print(f"Dimensions: {len(embedding)}")

    return vector_store

    



def retrieve_documents(vector_store, question):

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

    retrieved_docs = retriever.invoke(question)
    #print(retrieved_docs)

  
    context = "\n\n".join(
        f"Source: {doc.metadata.get('source', 'Unknown')}\n"
        f"Page: {doc.metadata.get('page', 0) + 1}\n"
        f"Content: {doc.page_content}"
        for doc in retrieved_docs
    )
 
    return context

def create_prompt():

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an insurance policy assistant.

            Extract policy information from the provided context.

            Return ONLY valid JSON.

            Use the following structure:

            {{
                "policy_number": "",
                "policyholder": "",
                "effective_date": "",
                "expiry_date": "",
                "address": "",
                "vehicle_details": {{
                    "registration_number": "",
                    "manufacturer": "",
                    "model": ""
                }},
                "cover_level": "",
                "policy_sections": [],
                "endorsements": [],
                "excesses": {{}},
                "additional_covers": {{}},
                "policy_limits": {{}},
                "permitted_use": [],
                "currency": "GBP",
                "is_fictional_sample": true
            }}

            Rules:
            - Extract only information present in the context.
            - Do not invent missing values.
            - Use null for unavailable information.
            - Return JSON without Markdown formatting.

            Context:
            {context}
            """
        ),
        ("human", "{question}")
    ])

    return prompt


def create_llm():

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    return llm

def generate_answer(question, vector_store, llm, prompt):

    # Retrieve formatted context
    context = retrieve_documents(
        vector_store,
        question
    )
    

    # Generate answer
    chain = prompt | llm | StrOutputParser()

    answer = chain.invoke({
        "context": context,
        "question": question
    })


    return {
        "question": question,
        "answer": answer
    }


def main():

    vector_store = indexing(folder_path)
    

    # Initialise LLM and prompt
    llm = create_llm()
    prompt = create_prompt()
 
    question = "Provide policy cover details for policy number NSM-2601-10482"

    result = generate_answer(
        question,
        vector_store,
        llm,
        prompt
    )

    # Step 1: Parse outer JSON if necessary
    if isinstance(result, str):
        result = json.loads(result)

    # Step 2: Parse nested JSON
    answer = result["answer"]

    if isinstance(answer, str):
        answer = json.loads(answer)

    # Step 3: Combine into a clean dictionary
    clean_output = {
        "question": result["question"],
        "answer": answer
    }

    # Step 4: Print formatted JSON
    print(json.dumps(clean_output, indent=4, ensure_ascii=False))

if __name__ == "__main__":
    main()


 
       










