"""Doküman yükleme scripti.

Kullanım:
    python scripts/load_documents.py                   # Varsayılan ./docs dizinini yükler
    python scripts/load_documents.py --docs ./data/docs # Özel dizin yükler
    python scripts/load_documents.py --clear            # Varolan veritabanını temizler
"""

import argparse
import sys
import os

# Proje kökünü Python path'e ekle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.document_loader import DocumentLoader
from src.vector_store import VectorStore
from src.config import config


def main():
    parser = argparse.ArgumentParser(description="Dokümanları yükler ve vektör veritabanına ekler.")
    parser.add_argument(
        "--docs",
        type=str,
        default=config.DOCS_DIR,
        help=f"Doküman dizini (varsayılan: {config.DOCS_DIR})",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Yüklemeden önce vektör veritabanını temizler",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=config.CHUNK_SIZE,
        help=f"Parça boyutu (varsayılan: {config.CHUNK_SIZE})",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=config.CHUNK_OVERLAP,
        help=f"Parça overlap (varsayılan: {config.CHUNK_OVERLAP})",
    )

    args = parser.parse_args()

    # Doküman dizinini kontrol et
    docs_dir = args.docs
    if not os.path.exists(docs_dir):
        print(f"\n❌ Doküman dizini bulunamadı: {docs_dir}")
        print(f"   Lütfen '{docs_dir}' dizinini oluşturun ve içine PDF, DOCX veya TXT dosyaları koyun.")
        sys.exit(1)

    # Vektör veritabanını temizle (opsiyonel)
    vector_store = VectorStore()
    if args.clear:
        vector_store.clear()

    # Dokümanları yükle ve parçala
    loader = DocumentLoader(docs_dir=docs_dir)
    chunks = loader.load_and_split()

    if not chunks:
        print("\n⚠️ Yüklenecek doküman bulunamadı.")
        print(f"   '{docs_dir}' dizinine PDF, DOCX, TXT veya MD dosyaları koyun.")
        sys.exit(0)

    # Vektör veritabanına ekle
    print(f"\n💾 Dokümanlar vektör veritabanına ekleniyor...")
    vector_store.add_documents(chunks)

    print(f"\n✅ İşlem tamamlandı!")
    print(f"   Toplam parça: {len(chunks)}")
    print(f"   Vektör sayısı: {vector_store.document_count}")


if __name__ == "__main__":
    main()