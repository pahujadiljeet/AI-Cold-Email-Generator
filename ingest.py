\
import os
from typing import List
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import TextLoader, DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def load_documents(input_dir: str):
    docs = []
    # Text and Markdown
    if os.path.isdir(input_dir):
        loader_txt = DirectoryLoader(
            input_dir,
            glob="**/*.txt",
            loader_cls=TextLoader,
            use_multithreading=True,
            show_progress=True,
        )
        loader_md = DirectoryLoader(
            input_dir,
            glob="**/*.md",
            loader_cls=TextLoader,
            use_multithreading=True,
            show_progress=True,
        )
        docs.extend(loader_txt.load())
        docs.extend(loader_md.load())

        # PDFs
        for root, _, files in os.walk(input_dir):
            for f in files:
                if f.lower().endswith(".pdf"):
                    pdf_path = os.path.join(root, f)
                    docs.extend(PyPDFLoader(pdf_path).load())
    else:
        raise FileNotFoundError(f"{input_dir} not found or not a directory")
    return docs

def chunk_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(docs)

def build_vectorstore(chroma_dir: str, input_dir: str, embed_model: str = DEFAULT_EMBED_MODEL):
    print(f"[ingest] Loading documents from {input_dir} ...")
    docs = load_documents(input_dir)
    print(f"[ingest] Loaded {len(docs)} raw docs")

    print("[ingest] Splitting documents ...")
    chunks = chunk_documents(docs)
    print(f"[ingest] Created {len(chunks)} chunks")

    embeddings = HuggingFaceEmbeddings(model_name=embed_model)

    print(f"[ingest] Building Chroma DB at {chroma_dir} ...")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=chroma_dir,
    )
    vectordb.persist()
    print("[ingest] Done.")
    return vectordb

if __name__ == "__main__":
    import argparse, os
    parser = argparse.ArgumentParser(description="Ingest portfolio documents into ChromaDB")
    parser.add_argument("--input_dir", type=str, default="./portfolio", help="Folder with your portfolio/resume/repo snippets")
    parser.add_argument("--chroma_dir", type=str, default="./data/chroma", help="Where to persist the Chroma DB")
    parser.add_argument("--embed_model", type=str, default=DEFAULT_EMBED_MODEL, help="HuggingFace model for embeddings")
    args = parser.parse_args()

    os.makedirs(args.chroma_dir, exist_ok=True)
    build_vectorstore(args.chroma_dir, args.input_dir, args.embed_model)
