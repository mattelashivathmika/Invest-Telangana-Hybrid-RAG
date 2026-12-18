
import os
import logging
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI
)
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

VECTOR_DIR = BASE_DIR / "vectorstore"

COLLECTION_NAME = "invest_telangana"

TOP_K = 6

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# 2. LOAD CHROMADB VECTOR DATABASE
# --------------------------------------------------

def load_vector_database():

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing from the .env file."
        )

    if not VECTOR_DIR.exists():
        raise FileNotFoundError(
            f"Vector database not found: {VECTOR_DIR}"
        )

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )

    db = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTOR_DIR),
        embedding_function=embeddings
    )

    logger.info("ChromaDB loaded successfully.")

    return db


# --------------------------------------------------
# 3. LOAD DOCUMENTS FOR BM25 SEARCH
# --------------------------------------------------

def load_documents(db):

    stored_data = db.get()

    contents = stored_data.get("documents") or []
    metadatas = stored_data.get("metadatas") or []

    if not contents:
        raise ValueError(
            "No documents found in ChromaDB. "
            "Run ingestion.py first."
        )

    documents = []

    for content, metadata in zip(contents, metadatas):

        if not content:
            continue

        documents.append(
            Document(
                page_content=content,
                metadata=metadata or {}
            )
        )

    if not documents:
        raise ValueError("No valid documents were loaded.")

    logger.info(
        "Loaded %d documents for BM25 search.",
        len(documents)
    )

    return documents


# --------------------------------------------------
# 4. RECIPROCAL RANK FUSION
# --------------------------------------------------

def reciprocal_rank_fusion(
    dense_results,
    sparse_results,
    k=60
):

    scores = {}
    documents = {}

    rankings = [
        dense_results,
        sparse_results
    ]

    for ranking in rankings:

        for rank, doc in enumerate(ranking, start=1):

            doc_id = (
                doc.metadata.get("page", 0),
                doc.page_content
            )

            scores[doc_id] = (
                scores.get(doc_id, 0) +
                (1 / (k + rank))
            )

            documents[doc_id] = doc

    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    return [
        documents[doc_id]
        for doc_id in ranked_ids
    ]


# --------------------------------------------------
# 5. HYBRID SEARCH
# --------------------------------------------------

def hybrid_search(
    query,
    db,
    documents,
    bm25,
    top_k=TOP_K
):

    if not query.strip():
        raise ValueError("Please enter a question.")

    # Dense vector search
    dense_results = db.similarity_search(
        query,
        k=top_k
    )

    # Keyword-based BM25 search
    tokenized_query = query.lower().split()

    bm25_scores = bm25.get_scores(
        tokenized_query
    )

    sparse_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:top_k]

    sparse_results = [
        documents[i]
        for i in sparse_indices
    ]

    # Combine dense and sparse results
    fused_results = reciprocal_rank_fusion(
        dense_results,
        sparse_results
    )

    logger.info(
        "Dense results: %d | BM25 results: %d | Combined: %d",
        len(dense_results),
        len(sparse_results),
        len(fused_results)
    )

    return fused_results[:top_k]


# --------------------------------------------------
# 6. GENERATE ANSWER USING GEMINI
# --------------------------------------------------

def generate_answer(query, retrieved_docs):

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing from the .env file."
        )

    if not retrieved_docs:
        return "I don't know based on the provided document."

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key,
        temperature=0
    )

    context = "\n\n".join(
        doc.page_content
        for doc in retrieved_docs
    )

    prompt = f"""
You are an intelligent RAG assistant for the
Invest Telangana Global Summit 2026 report.

Your task is to answer the user's question using
the information provided in the retrieved context.

INSTRUCTIONS:

1. Read all the retrieved context carefully.
2. Identify all information relevant to the question.
3. Combine information from different sections when necessary.
4. Give a clear, accurate and informative answer.
5. Include important figures, dates, sectors and examples
   when they are available in the context.
6. Do not invent facts or use outside knowledge.
7. If the context does not contain enough information,
   clearly mention what is missing.
8. Do not say "I don't know" if the answer can reasonably
   be derived from the provided context.

RETRIEVED CONTEXT:

{context}

USER QUESTION:

{query}

ANSWER:
"""

    response = llm.invoke(prompt)

    # Extract text from Gemini response
    if isinstance(response.content, list):

        answer = "\n".join(
            item["text"]
            for item in response.content
            if isinstance(item, dict)
            and item.get("type") == "text"
        )

    else:
        answer = str(response.content)

    return answer.strip()


# --------------------------------------------------
# 7. DISPLAY RETRIEVED DOCUMENTS
# --------------------------------------------------

def display_documents(documents):

    print("\n========== RETRIEVED DOCUMENTS ==========")

    for index, doc in enumerate(documents, start=1):

        print(f"\nDocument {index}:")
        print("-" * 60)

        print(doc.page_content)

        print("\nMetadata:", doc.metadata)

    print("\n=========================================")


# --------------------------------------------------
# 8. MAIN APPLICATION
# --------------------------------------------------

def main():

    print("\n========================================")
    print(" INVEST TELANGANA HYBRID RAG ASSISTANT")
    print("========================================")

    try:

        db = load_vector_database()

        documents = load_documents(db)

        tokenized_corpus = [
            doc.page_content.lower().split()
            for doc in documents
        ]

        bm25 = BM25Okapi(tokenized_corpus)

        logger.info("BM25 index created successfully.")

        while True:

            query = input(
                "\nEnter your question (or type exit): "
            ).strip()

            if query.lower() == "exit":
                print("\nThank you for using Invest Telangana RAG!")
                break

            if not query:
                print("Please enter a valid question.")
                continue

            try:

                retrieved_docs = hybrid_search(
                    query,
                    db,
                    documents,
                    bm25,
                    top_k=TOP_K
                )

                display_documents(retrieved_docs)

                print("\n========== GENERATED ANSWER ==========")

                answer = generate_answer(
                    query,
                    retrieved_docs
                )

                print(answer)

                print("\n======================================")

            except Exception as error:

                logger.exception(
                    "Question processing failed."
                )

                print(f"\nError: {error}")

    except Exception as error:

        logger.exception(
            "Application startup failed."
        )

        print(f"\nApplication Error: {error}")


# --------------------------------------------------
# 9. APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    main()
