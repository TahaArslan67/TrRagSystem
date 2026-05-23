import os
from dotenv import load_dotenv

load_dotenv(override=True)


class Config:
    # Ollama
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "gemma:2b-turkish-instruct-q4_K_M")

    # OpenAI (opsiyonel)
    OPENAI_API_KEY: str | None = os.getenv("OPENAI_API_KEY")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # Hangi LLM kullanılacağı: "ollama" veya "openai"
    @property
    def llm_provider(self) -> str:
        if self.OPENAI_API_KEY:
            return "openai"
        return "ollama"

    # Embedding
    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL",
        "intfloat/multilingual-e5-small",
    )

    # ChromaDB
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./data/chromadb")
    CHROMA_COLLECTION_NAME: str = os.getenv(
        "CHROMA_COLLECTION_NAME",
        "company_docs",
    )

    # Doküman
    DOCS_DIR: str = os.getenv("DOCS_DIR", "./docs")
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # Retriever
    RETRIEVER_K: int = int(os.getenv("RETRIEVER_K", "4"))


config = Config()