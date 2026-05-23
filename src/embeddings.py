"""Embedding modeli yapılandırması.

Türkçe/çok dilli dokümanlar için optimize edilmiş embedding modelleri kullanır.

Önerilen modeller:
- intfloat/multilingual-e5-small (çok dilli, 384 boyut, hızlı)
- intfloat/multilingual-e5-base (çok dilli, 768 boyut)
- BAAI/bge-m3 (çok dilli, yüksek performans)
"""

from langchain_huggingface import HuggingFaceEmbeddings

from src.config import config


def get_embedding_model() -> HuggingFaceEmbeddings:
    """HuggingFace embedding modelini döndürür."""
    model_name = config.EMBEDDING_MODEL

    # Multilingual-e5 modelleri için "query:" prefix'i gerekir
    # LangChain encode_kwargs ile bunu destekler
    model_kwargs = {
        "device": "cpu",
    }

    encode_kwargs = {
        "normalize_embeddings": True,
    }

    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs=model_kwargs,
        encode_kwargs=encode_kwargs,
    )

    print(f"🧠 Embedding modeli yüklendi: {model_name}")
    return embeddings