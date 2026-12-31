from langchain_community.document_loaders import PyPDFLoader,Docx2txtLoader,TextLoader,CSVLoader
import os

def load_document(file_path):

    extension = os.path.splitext(file_path)[1].lower()

    if extension == ".pdf":
        loader = PyPDFLoader(file_path)

    elif extension == ".docx":
        loader = Docx2txtLoader(file_path)

    elif extension == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")

    elif extension == ".csv":
        loader = CSVLoader(file_path, encoding="utf-8")

    else:
        raise ValueError(f"Unsupported file format: {extension}")

    documents = loader.load()

    return documents


def load_multiple_documents(file_paths):

    all_documents = []

    for file_path in file_paths:

        documents = load_document(file_path)

        all_documents.extend(documents)

    return all_documents


### Splitting the documents

from langchain_text_splitters import RecursiveCharacterTextSplitter

def Document_splitting(document) :
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 300,
        chunk_overlap = 20
    )

    chunks = splitter.split_documents(document)

    return chunks


### Embeddings and Database 

from langchain_chroma import Chroma
# from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_voyageai import VoyageAIEmbeddings
from dotenv import load_dotenv
load_dotenv()
import os

def embed_and_store(chunks) :
    embeddings = VoyageAIEmbeddings(
        model="voyage-4-lite",
        voyage_api_key=os.getenv("VOYAGE_API_KEY")
    )

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name="rag_collection",
        persist_directory="./chroma_db",
    )

    return vector_db