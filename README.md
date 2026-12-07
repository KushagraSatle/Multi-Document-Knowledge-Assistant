# 📚 Multi-Document Knowledge Assistant

An AI-powered **Multi-Document Knowledge Assistant** that allows users to upload multiple documents and ask questions based on their content. The application uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from uploaded documents and generate accurate, context-aware answers using Large Language Models (LLMs).

## 🚀 Features

- **Multiple Document Upload:** Upload PDF, DOCX, TXT, and CSV files.
- **Document Processing:** Extract text from documents using LangChain document loaders.
- **Text Chunking:** Split large documents into smaller chunks using `RecursiveCharacterTextSplitter`.
- **Vector Embeddings:** Generate embeddings using NVIDIA Embeddings.
- **Vector Database:** Store and retrieve document embeddings using ChromaDB.
- **Semantic Search:** Retrieve the most relevant document chunks based on user queries.
- **AI-Powered Responses:** Generate answers using Groq, Google Gemini, and NVIDIA models.
- **LLM Fallback Mechanism:** Automatically switch to alternative LLMs if the primary model fails.
- **Context-Aware Answers:** Generate responses based on retrieved document content.
- **Interactive UI:** Simple and user-friendly interface built with Streamlit.

## 🛠️ Tech Stack

Python → Core Programming Language

Streamlit → Frontend and User Interface

LangChain → RAG Pipeline and LLM Integration

NVIDIA Embeddings → Text Embedding Generation

ChromaDB → Vector Storage and Similarity Search

Groq → Primary LLM Provider

Google Gemini → Fallback LLM Provider

NVIDIA → Fallback LLM Provider

PyPDF → PDF Document Loading

Docx2txt → DOCX Document Loading

TextLoader → TXT Document Loading

CSVLoader → CSV Document Loading


## 🏗️ Project Architecture

The application follows a Retrieval-Augmented Generation (RAG) architecture.

```text
                User
                  |
                  v
          Streamlit Interface
                  |
                  v
          Upload Documents
                  |
                  v
          Document Loaders
                  |
                  v
           Text Extraction
                  |
                  v
            Text Chunking
                  |
                  v
          NVIDIA Embeddings
                  |
                  v
              ChromaDB
                  |
                  |
             User Query
                  |
                  v
          Similarity Search
                  |
                  v
          Retrieve Relevant
             Documents
                  |
                  v
           Context + Query
                  |
                  v
             LLM Model
          (Groq / Gemini /
               NVIDIA)
                  |
                  v
           Generated Answer
                  |
                  v
          Display in Streamlit
```

## 📂 Project Structure

```text
Multi-Document-Knowledge-Assistant/
│
├── app.py                 # Streamlit application
├── ingestion.py           # Document loading, splitting and embedding
├── retrive.py             # Document retrieval and response generation
│
├── uploaded_data/         # Uploaded documents
│
├── chroma_db/             # Persistent ChromaDB vector database
│
├── .env                   # API keys and environment variables
├── .gitignore             # Files excluded from Git
├── requirements.txt       # Project dependencies
└── README.md              # Project documentation
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Multi-Document-Knowledge-Assistant.git
```

### 2. Navigate to the Project Directory

```bash
cd Multi-Document-Knowledge-Assistant
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows PowerShell:**

```bash
.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure Environment Variables

Create a `.env` file in the root directory and add your API keys:

```env
NVIDIA_API_KEY=your_nvidia_api_key
GROQ_API_KEY=your_groq_api_key
GOOGLE_API_KEY=your_google_api_key
```

Replace the placeholder values with your actual API keys.

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔄 How It Works

### 1. Document Ingestion

Users upload multiple documents through the Streamlit interface.

The application supports:
- PDF
- DOCX
- TXT
- CSV

LangChain document loaders extract the text and metadata from the uploaded files.

### 2. Text Splitting

The extracted text is divided into smaller chunks using `RecursiveCharacterTextSplitter`.

Current configuration:

```python
RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=20
)
```

This makes document retrieval more efficient and helps provide relevant context to the LLM.

### 3. Embedding Generation

NVIDIA Embeddings convert text chunks into numerical vector representations.

These vectors capture the semantic meaning of the text.

### 4. Vector Storage

The generated embeddings and their associated document content are stored in ChromaDB.

The database is persisted locally in the `chroma_db/` directory.

### 5. Document Retrieval

When a user asks a question, the application performs semantic similarity search against the stored document embeddings.

The top 3 relevant document chunks are retrieved.

### 6. Response Generation

The retrieved document content is passed as context along with the user's question to the LLM.

The application uses a fallback mechanism:

1. Groq – Primary LLM
2. Google Gemini – First fallback
3. NVIDIA – Second fallback

The model generates a response based on the retrieved context.

## 🧠 RAG Pipeline

```text
Documents
    |
    v
Document Loading
    |
    v
Text Splitting
    |
    v
Embedding Generation
    |
    v
ChromaDB Storage
    |
    v
User Query
    |
    v
Similarity Search
    |
    v
Context Retrieval
    |
    v
LLM Response Generation
```

## 🔐 Environment Variables

The project requires API keys from the following providers:

| Environment Variable | Provider |
|---|---|
| `NVIDIA_API_KEY` | NVIDIA |
| `GROQ_API_KEY` | Groq |
| `GOOGLE_API_KEY` | Google AI Studio |

**Important:** Never upload your `.env` file or expose API keys on GitHub.

## 🔮 Future Improvements

- Add conversation-based question answering.
- Implement hybrid search (Keyword Search + Semantic Search).
- Integrate a reranking model to improve retrieval accuracy.
- Add metadata filtering for document-specific retrieval.
- Integrate RAG evaluation using RAGAS.
- Add user authentication and document management.
- Integrate PostgreSQL for storing user and application data.
- Deploy the application to a cloud platform.

## 🎯 Project Objective

The main objective of this project is to build an intelligent knowledge assistant that simplifies information retrieval from multiple documents using Large Language Models and Retrieval-Augmented Generation.

Instead of manually searching through lengthy documents, users can upload their files and interact with them through natural-language questions.

---

## 👨‍💻 Author

**Kushagra Satle**

B.Tech – Electronics and Communication Engineering

**Areas of Interest:** Data Science, Machine Learning, Deep Learning, and Generative AI.

---

⭐ If you find this project useful, consider giving it a star!
