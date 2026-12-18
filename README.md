# Invest Telangana Hybrid RAG Assistant

An AI-powered **Retrieval-Augmented Generation (RAG)** application that answers questions about the Invest Telangana Global Summit 2026 Report using Gemini AI, ChromaDB, BM25, and Hybrid Search.

## 1. Project Overview

The Invest Telangana Hybrid RAG Assistant is designed to extract information from the Invest Telangana Global Summit 2026 Report and provide relevant, context-based answers to user questions.

Instead of manually searching through a PDF document, users can ask questions in natural language. The application retrieves relevant information using both semantic and keyword-based search techniques and generates answers using Google's Gemini language model.

The project demonstrates how Large Language Models (LLMs), vector databases, and hybrid information retrieval can be combined to build an intelligent document question-answering system.

## 2. Problem Statement

Large PDF reports often contain extensive information about investment commitments, industrial development, government policies, business opportunities, and economic targets.

Finding specific information manually can be time-consuming.

This project addresses that problem by developing a document-based question-answering system that:

- Extracts information from PDF documents.
- Converts document content into smaller text chunks.
- Generates numerical embeddings for semantic retrieval.
- Uses keyword-based retrieval to identify exact matches.
- Combines multiple retrieval techniques to improve relevant document selection.
- Generates natural-language answers using Gemini AI.

## 3. Project Objectives

- Build a document-based RAG application.
- Implement fixed-size text chunking.
- Generate embeddings using Gemini.
- Store and retrieve document embeddings using ChromaDB.
- Implement keyword retrieval using BM25.
- Combine dense and sparse retrieval using Reciprocal Rank Fusion (RRF).
- Generate context-based answers using Gemini.
- Develop an interactive Streamlit interface.

## 4. Key Features

- **PDF Document Processing:** Loads and extracts content from the Invest Telangana Global Summit 2026 Report.
- **Text Chunking:** Divides extracted content into smaller, manageable chunks.
- **Gemini Embeddings:** Converts text chunks into numerical vector representations.
- **Vector Database:** Stores document embeddings in ChromaDB.
- **Semantic Search:** Retrieves information based on the meaning of a user's query.
- **BM25 Keyword Search:** Finds relevant content based on keyword matching.
- **Hybrid Retrieval:** Combines semantic and keyword-based search.
- **Reciprocal Rank Fusion:** Merges and ranks results from multiple retrieval systems.
- **AI Answer Generation:** Uses Gemini to generate answers from retrieved context.
- **Interactive Interface:** Provides a user-friendly application using Streamlit.

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Google Gemini AI | Answer generation |
| Gemini Embedding Model | Text embedding generation |
| LangChain | Document loading, splitting, and model integration |
| ChromaDB | Vector database |
| BM25 | Keyword-based information retrieval |
| Reciprocal Rank Fusion | Combines retrieval results |
| Streamlit | Web application interface |
| PyPDF | PDF document processing |
| python-dotenv | Environment variable management |
| Git and GitHub | Version control and project hosting |

## 6. System Architecture

The application follows a Retrieval-Augmented Generation architecture.

### Overall Workflow

1. **Document Input:** The Invest Telangana Global Summit 2026 PDF report is provided as the source document.
2. **Document Loading:** PyPDFLoader extracts text from PDF pages.
3. **Text Chunking:** CharacterTextSplitter divides the extracted text into smaller chunks.
4. **Embedding Generation:** Gemini Embedding Model converts each chunk into a vector representation.
5. **Vector Storage:** ChromaDB stores the embeddings and associated document content.
6. **User Query:** The user enters a question through the Streamlit interface.
7. **Dense Retrieval:** ChromaDB performs semantic similarity search.
8. **Sparse Retrieval:** BM25 performs keyword-based search.
9. **Hybrid Retrieval:** Both result sets are combined using Reciprocal Rank Fusion.
10. **Context Preparation:** The most relevant documents are selected.
11. **Answer Generation:** Gemini generates a natural-language answer using the retrieved context.
12. **Output:** The answer and retrieved documents are displayed in the Streamlit application.

### Architecture Diagram

```text
          PDF REPORT
               |
               v
        Document Loading
               |
               v
          Text Chunking
               |
               v
       Gemini Embeddings
               |
               v
           ChromaDB
               |
               |
       USER QUESTION
               |
          /         \
         v           v
   Dense Search   BM25 Search
   (ChromaDB)     (Keyword)
         |           |
         v           v
     Semantic     Keyword
     Results      Results
         \           /
          \         /
               v
       Reciprocal Rank
           Fusion
               |
               v
       Relevant Documents
               |
               v
        Gemini LLM
               |
               v
        Generated Answer
               |
               v
       Streamlit Interface
```

## 7. Important Concepts Explained

### 7.1 Retrieval-Augmented Generation (RAG)

RAG stands for Retrieval-Augmented Generation.

It is an approach that combines information retrieval with Large Language Models.

Rather than relying only on information learned during model training, RAG retrieves relevant information from an external knowledge source and provides it to the language model as context.

**RAG consists of three main stages:**

- Retrieval: Finds relevant information from the document collection.
- Augmentation: Adds the retrieved information to the prompt.
- Generation: Generates an answer using the provided context.

**Benefit:** Helps the language model answer questions using the supplied document rather than relying entirely on its general knowledge.

### 7.2 Document Loading

Document loading is the process of extracting text from source documents.

In this project, PyPDFLoader is used to read the Invest Telangana PDF report.

The extracted content is converted into document objects that can be processed further.

### 7.3 Text Chunking

Chunking means dividing large documents into smaller text segments.

Large documents cannot always be processed efficiently as a single unit. Chunking makes information retrieval more manageable.

This project uses:

**Fixed-Size Chunking**

- Divides text into chunks based on a specified character count.
- Uses a chunk size of 1,000 characters.
- Uses a chunk overlap of 150 characters.

**Chunk Overlap:** A portion of text is repeated between consecutive chunks to preserve context that might otherwise be lost at chunk boundaries.

### 7.4 Embeddings

Embeddings are numerical representations of text.

The Gemini Embedding Model converts text chunks and user queries into vectors.

Texts with similar meanings can have similar vector representations, allowing semantic search to identify relevant information even when the exact keywords differ.

### 7.5 Vector Database – ChromaDB

ChromaDB is a vector database used to store and retrieve embeddings.

In this project, it stores:

- Document embeddings.
- Original text chunks.
- Associated document metadata.

When a user asks a question, ChromaDB searches for semantically similar document chunks.

### 7.6 Semantic Search (Dense Retrieval)

Semantic search identifies information based on meaning rather than only exact keyword matches.

For example:

User question: "What is Telangana's economic growth target?"

The system can retrieve relevant information even if the document uses different wording.

### 7.7 BM25 (Sparse Retrieval)

BM25 is a keyword-based information retrieval algorithm.

It ranks documents according to how relevant their terms are to a search query.

For example:

User question: "What is the investment commitment for data centres?"

BM25 can identify document chunks containing important terms such as:

- Data centres.
- Investment.
- Commitment.

BM25 is useful when exact names, figures, policy references, and technical terms matter.

### 7.8 Hybrid Search

Hybrid Search combines two retrieval methods:

1. Dense Retrieval – Semantic similarity search using embeddings.
2. Sparse Retrieval – Keyword-based search using BM25.

Using both methods helps identify relevant information through meaning and exact terminology.

### 7.9 Reciprocal Rank Fusion (RRF)

Reciprocal Rank Fusion is a ranking technique used to combine results from multiple search systems.

Instead of directly comparing scores from different retrieval methods, RRF uses the ranking positions of documents.

The formula is:

**RRF Score:**

RRF(d) = Σ 1 / (k + rank(d))

Where:

- d = Retrieved document.
- k = Ranking constant.
- rank(d) = Position of the document in a retrieval result list.

Documents appearing near the top of multiple retrieval lists receive higher combined scores.

**Benefit:** Helps combine dense and sparse retrieval results into a single ranked list.

### 7.10 Large Language Model (LLM)

A Large Language Model is an AI model trained to understand and generate human language.

This project uses Google's Gemini model to generate answers from the retrieved document context.

The model receives:

- User question.
- Relevant retrieved document chunks.
- Instructions to answer using the supplied context.

### 7.11 Streamlit

Streamlit is a Python framework used to build interactive web applications.

In this project, Streamlit provides:

- A question input field.
- An answer display section.
- Retrieved document information.
- An interactive interface for testing the RAG system.

## 8. Project Structure

```text
Invest-Telangana-Hybrid-RAG/
│
├── data/
│   └── Invest Telangana Global Summit 2026 Report.pdf
│
├── app.py
├── ingestion.py
├── retrieval.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

### File Descriptions

| File / Folder | Description |
|---|---|
| data/ | Contains the source PDF report |
| app.py | Streamlit application interface |
| ingestion.py | Loads, chunks, embeds, and stores documents |
| retrieval.py | Implements hybrid retrieval and answer generation |
| requirements.txt | Contains project dependencies |
| .env.example | Example environment variable configuration |
| .gitignore | Excludes sensitive and generated files |
| README.md | Project documentation |

**Generated folder:** The `vectorstore/` directory is created during ingestion and stores the ChromaDB database locally. It is excluded from GitHub.

## 9. Installation and Setup

### Prerequisites

- Python 3.12 or compatible Python version.
- Google Gemini API key.
- Git.
- VS Code or another Python IDE.

### Step 1: Clone the Repository

```bash
git clone https://github.com/mattelashivathmika/Invest-Telangana-Hybrid-RAG.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Invest-Telangana-Hybrid-RAG
```

### Step 3: Create a Virtual Environment

Windows:

```powershell
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

```powershell
.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### Step 6: Configure the Gemini API Key

Create a file named `.env` in the project root directory.

Add:

```env
GOOGLE_API_KEY=your_actual_google_api_key
```

Replace the placeholder with your own API key.

**Important:** Never upload your actual `.env` file or API key to GitHub.

## 10. Running the Application

### Step 1: Perform Document Ingestion

Run:

```powershell
python ingestion.py
```

This performs:

- PDF loading.
- Text extraction.
- Text chunking.
- Embedding generation.
- ChromaDB vector storage.

The vector database is created locally in the `vectorstore/` directory.

### Step 2: Run the Retrieval System (CLI)

```powershell
python retrieval.py
```

This starts the command-line RAG assistant.

### Step 3: Run the Streamlit Application

```powershell
python -m streamlit run app.py
```

The application opens in your browser.

Enter a question about the Invest Telangana Global Summit 2026 Report to receive an AI-generated answer.

**Note:** Run ingestion before starting the application if the local vector database has not been created.

## 11. Sample Questions

The following questions can be used to test the application:

1. What is the main objective of the Invest Telangana Global Summit 2026?
2. Which sectors received major investment commitments?
3. What is Telangana's economic growth target for 2047?
4. What are the major industrial policies announced during the summit?
5. What is the role of data centres in Telangana's investment strategy?
6. What are the major manufacturing opportunities?
7. What is the three-zone development model?
8. What international partnerships were discussed during the summit?

## 12. Testing and Results

The system was tested using questions related to the source PDF report.

The testing focused on:

- Successful PDF loading.
- Correct text extraction.
- Successful chunk generation.
- Gemini embedding generation.
- ChromaDB vector database creation.
- BM25 keyword retrieval.
- Semantic retrieval.
- Hybrid retrieval using RRF.
- Gemini answer generation.
- Streamlit application functionality.

### Example Test Case 1

**Question:** What is the main objective of the Invest Telangana Global Summit 2026?

**Expected information:**

- Telangana Rising 2047 economic roadmap.
- Economic growth targets.
- Industrial development.
- Investment commitments.
- Global partnerships.

### Example Test Case 2

**Question:** Which sectors received major investment commitments?

**Expected information:**

- Data Centres.
- Power and Clean Technology.
- Manufacturing.
- Automobiles and Electric Vehicles.
- Electronics and Semiconductors.
- Life Sciences and Pharmaceuticals.
- Tourism and Hospitality.

The application successfully retrieved relevant document content and generated answers for these test questions.

## 13. Advantages of the Project

- Reduces manual PDF searching.
- Provides natural-language question answering.
- Combines semantic and keyword-based retrieval.
- Uses an external knowledge source for context-based answers.
- Supports domain-specific document analysis.
- Provides an interactive user interface.
- Can be extended to support multiple documents.

## 14. Current Limitations

- The application currently uses a single source PDF.
- Answer quality depends on document quality and retrieval relevance.
- Incorrect or incomplete source information can affect generated answers.
- The system requires an active Gemini API connection.
- The local ChromaDB database must be created through ingestion before retrieval.
- Very specific questions may require better chunking or retrieval tuning.

## 15. Future Enhancements

- Support multiple PDF documents.
- Add document upload functionality.
- Implement metadata-based filtering.
- Experiment with different chunking strategies.
- Add retrieval evaluation metrics such as Precision@K, Recall@K, and MRR.
- Improve duplicate and overlapping chunk handling.
- Add reranking for improved retrieval relevance.
- Introduce chat history and conversational memory.
- Deploy the application using Streamlit Community Cloud or another hosting platform.
- Add document citations and source-page references to generated answers.

## 16. Learning Outcomes

Through this project, the following concepts and practical skills were explored:

- Understanding Retrieval-Augmented Generation.
- Working with PDF documents.
- Implementing text chunking.
- Generating text embeddings.
- Using vector databases.
- Understanding dense and sparse retrieval.
- Implementing BM25.
- Combining search results using Reciprocal Rank Fusion.
- Integrating Gemini AI with Python.
- Building an interactive application using Streamlit.
- Managing project dependencies and environment variables.
- Using Git and GitHub for version control.

## 17. Conclusion

The Invest Telangana Hybrid RAG Assistant demonstrates how Retrieval-Augmented Generation can be used to build an intelligent document question-answering application.

By combining Gemini embeddings, ChromaDB, BM25, and Reciprocal Rank Fusion, the system retrieves relevant information using both semantic meaning and keyword matching.

The retrieved context is then passed to Gemini to generate natural-language answers.

This project provides practical experience in Generative AI, information retrieval, vector databases, and end-to-end RAG application development.

## 18. Repository

**GitHub:** https://github.com/mattelashivathmika/Invest-Telangana-Hybrid-RAG

---

**Developed as a practical Generative AI and RAG project.**
