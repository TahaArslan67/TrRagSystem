"""Komut satırından RAG sorgulama scripti.

Kullanım:
    python scripts/query.py "Şirket politikası nedir?"
    python scripts/query.py --interactive
"""

import argparse
import sys
import os

# Proje kökünü Python path'e ekle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag_chain import RAGChain
from src.vector_store import VectorStore


def main():
    parser = argparse.ArgumentParser(description="Dokümanlara soru sor")
    parser.add_argument("question", nargs="?", type=str, help="Soru metni")
    parser.add_argument(
        "--interactive", "-i",
        action="store_true",
        help="Interaktif mod",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=4,
        help="Kaç doküman parçası getirilecek (varsayılan: 4)",
    )

    args = parser.parse_args()

    # Vektör veritabanını kontrol et
    vector_store = VectorStore()
    if not vector_store.is_populated:
        print("❌ Vektör veritabanı boş!")
        print("   Önce 'python scripts/load_documents.py' ile dokümanları yükleyin.")
        sys.exit(1)

    # RAG zincirini oluştur
    rag = RAGChain(vector_store=vector_store)

    if args.interactive:
        print("\n" + "=" * 60)
        print("📚 TrRagSystem - Soru-Cevap Asistanı")
        print("=" * 60)
        print("Çıkmak için 'q' veya 'exit' yazın.\n")

        while True:
            try:
                question = input("❓ Soru: ")
                if question.lower() in ("q", "exit", "quit"):
                    break
                if not question.strip():
                    continue

                print("\n🤔 Yanıtlanıyor...\n")
                answer = rag.query_with_sources(question)
                print(f"💡 Cevap:\n{answer}\n")
                print("-" * 60 + "\n")

            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"❌ Hata: {e}\n")

        print("👋 Görüşmek üzere!")
    else:
        if not args.question:
            parser.print_help()
            sys.exit(1)

        print("\n🤔 Yanıtlanıyor...\n")
        answer = rag.query_with_sources(args.question)
        print(f"💡 Cevap:\n{answer}\n")


if __name__ == "__main__":
    main()