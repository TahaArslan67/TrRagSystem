"""Doküman yükleme ve parçalama modülü."""

import os
from typing import List

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from src.config import config


class DocumentLoader:
    """Farklı formatlardaki dokümanları yükler ve parçalara ayırır."""

    SUPPORTED_EXTENSIONS = {
        ".pdf": lambda path: PyPDFLoader(path),
        ".txt": lambda path: TextLoader(path, encoding="utf-8"),  # Türkçe karakterler için utf-8
        ".md": lambda path: TextLoader(path, encoding="utf-8"),
        ".docx": lambda path: Docx2txtLoader(path),
    }

    def __init__(self, docs_dir: str = None):
        self.docs_dir = docs_dir or config.DOCS_DIR

    def load_single_document(self, file_path: str) -> List[Document]:
        """Tek bir dosyayı yükler."""
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Desteklenmeyen dosya formatı: {ext}. "
                f"Desteklenenler: {list(self.SUPPORTED_EXTENSIONS.keys())}"
            )

        loader_class = self.SUPPORTED_EXTENSIONS[ext]
        loader = loader_class(file_path)
        documents = loader.load()

        # Metadata ekle
        for doc in documents:
            doc.metadata["source"] = file_path
            doc.metadata["filename"] = os.path.basename(file_path)

        return documents

    def load_all_documents(self) -> List[Document]:
        """Doküman dizinindeki tüm dosyaları yükler."""
        if not os.path.exists(self.docs_dir):
            raise FileNotFoundError(
                f"Doküman dizini bulunamadı: {self.docs_dir}. "
                f"Lütfen '{self.docs_dir}' dizinini oluşturun ve içine dokümanlarınızı koyun."
            )

        all_documents = []
        supported_files = []

        for root, _, files in os.walk(self.docs_dir):
            for file in files:
                ext = os.path.splitext(file)[1].lower()
                if ext in self.SUPPORTED_EXTENSIONS:
                    file_path = os.path.join(root, file)
                    supported_files.append(file_path)

        if not supported_files:
            print(f"[UYARI] '{self.docs_dir}' içinde desteklenen dosya bulunamadı.")
            return []

        for file_path in supported_files:
            try:
                docs = self.load_single_document(file_path)
                all_documents.extend(docs)
                print(f"  ✓ {os.path.basename(file_path)} ({len(docs)} sayfa/parça)")
            except Exception as e:
                print(f"  ✗ {os.path.basename(file_path)} yüklenemedi: {e}")

        return all_documents

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Dokümanları belirtilen boyutta parçalara ayırır."""
        if not documents:
            return []

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ".", " ", ""],
        )

        chunks = text_splitter.split_documents(documents)
        print(f"  → {len(documents)} doküman {len(chunks)} parçaya ayrıldı")
        return chunks

    def load_and_split(self) -> List[Document]:
        """Tüm dokümanları yükler ve parçalara ayırır (tek adım)."""
        print(f"\n📂 Dokümanlar yükleniyor: {self.docs_dir}")
        documents = self.load_all_documents()

        if not documents:
            return []

        print(f"📄 Toplam {len(documents)} sayfa/parça yüklendi")
        chunks = self.split_documents(documents)
        return chunks