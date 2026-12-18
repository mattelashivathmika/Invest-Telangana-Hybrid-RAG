
import os
import logging
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

# Project configuration
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

PDF_PATH = BASE_DIR / "data" / "Invest Telangana Global Summit 2026 Report.pdf"
VECTOR_DIR = BASE_DIR / "vectorstore"

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


def load_pdf():
    """Load and extract text from the reference PDF."""

    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF file not found: {PDF_PATH}")

    loader = PyPDFLoader(str(PDF_PATH))
    documents = loader.load()

    if not documents:
        raise ValueError("The PDF contains no extractable text.")

    logger.info("Successfully loaded %d pages.", len(documents))

    return documents


def split_documents(documents):
    """Split documents using fixed-size character chunking."""

    splitter = CharacterTextSplitter(
        separator="",
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len
    )

    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError("No chunks were generated.")

    logger.info("Generated %d chunks.", len(chunks))

    return chunks


def create_vector_database(chunks):
    """Generate embeddings and store chunks in ChromaDB."""

    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("GOOGLE_API_KEY is missing in the .env file.")

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=api_key
    )

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="invest_telangana",
        persist_directory=str(VECTOR_DIR)
    )

    logger.info("ChromaDB vector database created successfully.")

    return db


def main():

    try:
        logger.info("Starting data ingestion pipeline...")

        documents = load_pdf()

        chunks = split_documents(documents)

        create_vector_database(chunks)

        logger.info("Data ingestion completed successfully!")

        print("\n========== INGESTION SUMMARY ==========")
        print(f"PDF pages loaded : {len(documents)}")
        print(f"Chunks generated : {len(chunks)}")
        print("Vector database  : ChromaDB")
        print("Chunking method  : Fixed-size")
        print("=======================================")

    except Exception:
        logger.exception("Data ingestion failed.")
        raise


if __name__ == "__main__":
    main()
