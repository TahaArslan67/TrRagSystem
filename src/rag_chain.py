"""RAG (Retrieval-Augmented Generation) zinciri.

Dokümanlardan alınan bağlam ile LLM kullanarak soru-cevap yapar.
"""

from typing import List

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_community.chat_models import ChatOllama

from src.config import config
from src.vector_store import VectorStore


# Türkçe RAG için sistem promptu
SYSTEM_PROMPT = """Sen bir şirket doküman asistanısın. 
Sana verilen bağlamdaki bilgileri kullanarak soruları cevapla.

Kurallar:
1. Sadece verilen bağlamdaki bilgileri kullan. Başka bilgi ekleme.
2. Cevabı bağlamda bulamıyorsan "Bu bilgi dokümanlarda bulunamadı" de.
3. Türkçe cevap ver.
4. Kısa ve öz cevaplar ver.
5. Varsa hangi dokümandan aldığını belirt.

Bağlam:
{context}"""


class RAGChain:
    """RAG sorgulama zinciri."""

    def __init__(self, vector_store: VectorStore = None):
        self.vector_store = vector_store or VectorStore()
        self._chain = None

    def _get_llm(self):
        """LLM modelini döndürür (Ollama veya OpenAI)."""
        if config.llm_provider == "openai":
            return ChatOpenAI(
                model=config.OPENAI_MODEL,
                temperature=0.1,
                api_key=config.OPENAI_API_KEY,
            )
        else:
            try:
                # Ollama bağlantısını test et
                import urllib.request
                req = urllib.request.Request(f"{config.OLLAMA_BASE_URL}/api/tags")
                urllib.request.urlopen(req, timeout=3)
            except Exception:
                print("⚠️ Ollama sunucusuna bağlanılamadı!")
                print("   Çözüm: https://ollama.ai adresinden Ollama'yı kurun")
                print("   veya .env dosyasına OPENAI_API_KEY ekleyerek OpenAI kullanın.")
                raise ConnectionError(
                    f"Ollama ({config.OLLAMA_BASE_URL}) bağlantı hatası. "
                    "Ollama'yı kurmak için: https://ollama.ai\n"
                    "Alternatif: .env dosyasına OPENAI_API_KEY ekleyin."
                )

            return ChatOllama(
                model=config.OLLAMA_MODEL,
                temperature=0.1,
                base_url=config.OLLAMA_BASE_URL,
            )

    def _build_chain(self):
        """RAG zincirini oluşturur."""
        llm = self._get_llm()
        retriever = self.vector_store.get_retriever()

        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            ("human", "{input}"),
        ])

        combine_docs_chain = create_stuff_documents_chain(llm, prompt)
        self._chain = create_retrieval_chain(retriever, combine_docs_chain)

        provider = config.llm_provider
        model_name = config.OLLAMA_MODEL if provider == "ollama" else config.OPENAI_MODEL
        print(f"🤖 LLM yüklendi: {provider} / {model_name}")

    def query(self, question: str) -> dict:
        """Bir soruyu cevaplar.

        Returns:
            dict: {"answer": str, "source_documents": List[Document], "sources": List[str]}
        """
        if self._chain is None:
            self._build_chain()

        result = self._chain.invoke({"input": question})

        # Kaynak doküman bilgilerini al
        source_docs = result.get("context", [])
        sources = list(set(
            doc.metadata.get("filename", "Bilinmeyen")
            for doc in source_docs
            if doc.metadata.get("filename")
        ))

        return {
            "answer": result["answer"],
            "source_documents": source_docs,
            "sources": sources,
        }

    def query_with_sources(self, question: str) -> str:
        """Soruyu cevaplar ve kaynaklarıyla birlikte metin olarak döndürür."""
        result = self.query(question)
        answer = result["answer"]

        if result["sources"]:
            sources_str = "\n\n📚 **Kaynaklar:**\n" + "\n".join(
                f"- {s}" for s in result["sources"]
            )
            answer += sources_str

        return answer