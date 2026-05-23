"""Vektör veritabanı (ChromaDB) yönetimi."""

import os
from typing import List, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from src.config import config
from src.embeddings import get_embedding_model


class VectorStore:
    """ChromaDB tabanlı vektör veritabanı."""

    def __init__(self):
        self.embedding_model = get_embedding_model()
        self._db: Optional[Chroma] = None

    @property
    def db(self) -> Chroma:
        if self._db is None:
            self._db = self._load_or_create()
        return self._db

    def _load_or_create(self) -> Chroma:
        """Varolan veritabanını yükler veya yenisini oluşturur."""
        persist_dir = config.CHROMA_PERSIST_DIR
        os.makedirs(persist_dir, exist_ok=True)

        return Chroma(
            persist_directory=persist_dir,
            embedding_function=self.embedding_model,
            collection_name=config.CHROMA_COLLECTION_NAME,
        )

    def add_documents(self, documents: List[Document]) -> None:
        """Dokümanları vektör veritabanına ekler."""
        if not documents:
            print("⚠️ Eklenecek doküman yok.")
            return

        # Chroma 0.5+ otomatik persist eder
        self.db.add_documents(documents)

        count = self.document_count
        print(f"✅ {len(documents)} parça vektör veritabanına eklendi.")
        print(f"📊 Toplam vektör sayısı: {count}")

    def get_retriever(self, k: int = None) -> VectorStoreRetriever:
        """Sorgulama için retriever döndürür."""
        k = k or config.RETRIEVER_K
        return self.db.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k},
        )

    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """Benzerlik araması yapar."""
        return self.db.similarity_search(query, k=k)

    def clear(self) -> None:
        """Veritabanını temizler."""
        import shutil
        persist_dir = config.CHROMA_PERSIST_DIR
        if os.path.exists(persist_dir):
            shutil.rmtree(persist_dir)
            print(f"🗑️ Vektör veritabanı temizlendi: {persist_dir}")
        self._db = None

    @property
    def is_populated(self) -> bool:
        """Veritabanında veri olup olmadığını kontrol eder."""
        try:
            return self.document_count > 0
        except Exception:
            return False

    @property
    def document_count(self) -> int:
        """Vektör veritabanındaki doküman sayısını döndürür."""
        try:
            return self.db._collection.count()
        except Exception:
            return 0