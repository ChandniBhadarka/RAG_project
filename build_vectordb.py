import os
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
# ================================
# PATHS
# ================================
PDF_DIR = "data/research_papers"
VECTOR_DB_PATH = "vectordb/faiss_index"

# ================================
# EMBEDDING MODEL (SBERT)
# ================================
from langchain_community.embeddings import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)
    

# ================================
# LOAD PDFs
# ================================
documents = []

for file in os.listdir(PDF_DIR):
    if file.endswith(".pdf"):
        loader = PyPDFLoader(os.path.join(PDF_DIR, file))
        documents.extend(loader.load())

print(f"Loaded {len(documents)} pages from PDFs")

# ================================
# CHUNKING
# ================================
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

chunks = text_splitter.split_documents(documents)
print(f"Created {len(chunks)} text chunks")

# ================================
# CREATE FAISS VECTOR DB
# ================================
vectorstore = FAISS.from_documents(chunks, embeddings)

# ================================
# SAVE VECTOR DB
# ================================
vectorstore.save_local(VECTOR_DB_PATH)

print("✅ FAISS vector database created and saved")