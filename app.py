
import streamlit as st
import logging

from rank_bm25 import BM25Okapi

from retrieval import (
    load_vector_database,
    load_documents,
    hybrid_search,
    generate_answer
)


# -----------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="Invest Telangana Hybrid RAG",
    page_icon="🏢",
    layout="wide"
)


# -----------------------------------------
# LOGGING
# -----------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# -----------------------------------------
# LOAD RAG COMPONENTS
# -----------------------------------------

@st.cache_resource
def initialize_rag():

    db = load_vector_database()

    documents = load_documents(db)

    tokenized_corpus = [
        doc.page_content.lower().split()
        for doc in documents
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    return db, documents, bm25


# -----------------------------------------
# APPLICATION HEADER
# -----------------------------------------

st.title("🏢 Invest Telangana Hybrid RAG Assistant")

st.write(
    "Ask questions about the Invest Telangana Global Summit 2026 report."
)

st.divider()


# -----------------------------------------
# INITIALIZE APPLICATION
# -----------------------------------------

try:

    with st.spinner("Loading Hybrid RAG system..."):

        db, documents, bm25 = initialize_rag()

    st.success("Hybrid RAG system is ready!")

except Exception as error:

    st.error(f"Unable to initialize the RAG system: {error}")
    st.stop()


# -----------------------------------------
# USER QUESTION
# -----------------------------------------

st.subheader("Ask Your Question")

query = st.text_input(
    "Enter your question:",
    placeholder="Example: What is the main objective of the summit?"
)


# -----------------------------------------
# PROCESS QUESTION
# -----------------------------------------

if st.button("Get Answer", type="primary"):

    if not query.strip():

        st.warning("Please enter a question.")

    else:

        try:

            with st.spinner("Searching documents and generating answer..."):

                retrieved_docs = hybrid_search(
                    query,
                    db,
                    documents,
                    bm25,
                    top_k=6
                )

                answer = generate_answer(
                    query,
                    retrieved_docs
                )

            st.subheader("Generated Answer")

            st.write(answer)

            with st.expander("View Retrieved Documents"):

                for index, doc in enumerate(
                    retrieved_docs,
                    start=1
                ):

                    st.markdown(f"**Document {index}**")

                    st.write(doc.page_content)

                    st.caption(
                        f"Page: {doc.metadata.get('page_label', 'Unknown')}"
                    )

                    st.divider()

        except Exception as error:

            logger.exception("Question processing failed.")

            st.error(f"An error occurred: {error}")


# -----------------------------------------
# SIDEBAR
# -----------------------------------------

with st.sidebar:

    st.header("About the Project")

    st.write(
        "This application uses Hybrid Retrieval-Augmented "
        "Generation (RAG) to answer questions from the "
        "Invest Telangana Global Summit 2026 report."
    )

    st.divider()

    st.subheader("Technologies")

    st.write("""
    - Python
    - Streamlit
    - LangChain
    - Gemini Embeddings
    - Gemini LLM
    - ChromaDB
    - BM25
    - Reciprocal Rank Fusion
    """)

    st.divider()

    st.caption("Invest Telangana Hybrid RAG Project")
