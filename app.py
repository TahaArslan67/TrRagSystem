"""TrRagSystem - Türkçe RAG Chatbot (Streamlit Arayüzü)

Kullanım:
    streamlit run app.py
"""

import os
import sys
import streamlit as st

# Proje kökünü Python path'e ekle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.rag_chain import RAGChain
from src.vector_store import VectorStore
from src.document_loader import DocumentLoader
from src.config import config


# Sayfa yapılandırması
st.set_page_config(
    page_title="TrRAG System - Doküman Asistanı",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS Stili
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #888;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .assistant-message {
        background-color: #f5f5f5;
        border-left: 4px solid #4caf50;
    }
    .source-info {
        font-size: 0.8rem;
        color: #666;
        margin-top: 0.3rem;
    }
    .stButton button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Session state'i başlat."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain = None
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = None
    if "db_ready" not in st.session_state:
        st.session_state.db_ready = False
    if "db_info" not in st.session_state:
        st.session_state.db_info = ""


def check_database():
    """Veritabanı durumunu kontrol et."""
    if st.session_state.vector_store is None:
        try:
            st.session_state.vector_store = VectorStore()
        except Exception as e:
            st.error(f"Vektör veritabanı bağlantı hatası: {e}")
            return False

    is_populated = st.session_state.vector_store.is_populated
    count = st.session_state.vector_store.document_count if is_populated else 0

    st.session_state.db_ready = is_populated
    if is_populated:
        st.session_state.db_info = f"✅ {count} vektör hazır"
    else:
        st.session_state.db_info = "⚠️ Veritabanı boş"

    return is_populated


def initialize_rag():
    """RAG zincirini başlat."""
    if st.session_state.rag_chain is None and st.session_state.db_ready:
        try:
            with st.spinner("🤖 RAG sistemi başlatılıyor..."):
                st.session_state.rag_chain = RAGChain(
                    vector_store=st.session_state.vector_store
                )
        except Exception as e:
            st.error(f"RAG sistemi başlatılamadı: {e}")


def load_documents():
    """Dokümanları yükle."""
    docs_dir = config.DOCS_DIR
    if not os.path.exists(docs_dir):
        os.makedirs(docs_dir, exist_ok=True)
        st.warning(f"📁 '{docs_dir}' dizini oluşturuldu. Lütfen içine dokümanlarınızı koyun.")
        return False

    try:
        loader = DocumentLoader(docs_dir=docs_dir)
        chunks = loader.load_and_split()

        if not chunks:
            st.warning(f"⚠️ '{docs_dir}' içinde desteklenen dosya bulunamadı.")
            return False

        with st.spinner(f"💾 {len(chunks)} parça vektör veritabanına ekleniyor..."):
            st.session_state.vector_store = VectorStore()
            st.session_state.vector_store.add_documents(chunks)

        st.success(f"✅ {len(chunks)} parça başarıyla yüklendi!")
        check_database()
        return True

    except Exception as e:
        st.error(f"❌ Doküman yükleme hatası: {e}")
        return False


def main():
    init_session_state()
    check_database()
    initialize_rag()

    # Sidebar
    with st.sidebar:
        st.markdown('<p class="main-header">📚 TrRAG</p>', unsafe_allow_html=True)
        st.markdown('<p class="sub-header">Türkçe RAG Sistemi</p>', unsafe_allow_html=True)

        st.divider()

        # Veritabanı durumu
        st.subheader("📊 Sistem Durumu")
        st.info(st.session_state.db_info)

        # Doküman yükleme
        st.subheader("📂 Doküman Yönetimi")
        if st.button("🔄 Dokümanları Yeniden Yükle", use_container_width=True):
            load_documents()
            st.rerun()

        with st.expander("⚙️ Ayarlar", expanded=False):
            st.caption(f"**Doküman Dizini:** `{config.DOCS_DIR}`")
            st.caption(f"**Embedding:** `{config.EMBEDDING_MODEL}`")
            st.caption(f"**LLM:** `{config.llm_provider}`")
            st.caption(f"**Chunk Size:** `{config.CHUNK_SIZE}`")
            st.caption(f"**Retriever K:** `{config.RETRIEVER_K}`")

        st.divider()

        # Yardım
        with st.expander("💡 Yardım", expanded=False):
            st.markdown("""
            **Nasıl Kullanılır:**
            1. `./docs` dizinine PDF, DOCX veya TXT dosyaları koyun
            2. "Dokümanları Yeniden Yükle" butonuna tıklayın
            3. Aşağıdan sorularınızı sorun

            **Desteklenen Formatlar:**
            - PDF (.pdf)
            - Word (.docx)
            - Metin (.txt, .md)
            """)

        st.divider()
        st.caption(f"TrRAG System v1.0")

    # Ana sayfa - Chat arayüzü
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(
            '<p class="main-header" style="text-align: center;">💬 Doküman Asistanı</p>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="sub-header" style="text-align: center;">Şirket dokümanlarınıza soru sorun</p>',
            unsafe_allow_html=True,
        )

    # Mesaj geçmişini göster
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message and message["sources"]:
                sources_text = "📚 **Kaynaklar:** " + ", ".join(message["sources"])
                st.caption(sources_text)

    # Chat input
    if prompt := st.chat_input("Dokümanlara soru sorun..."):
        # Kullanıcı mesajını ekle
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Asistan cevabı
        if not st.session_state.db_ready:
            with st.chat_message("assistant"):
                st.error("⚠️ Vektör veritabanı boş!")
                st.info("Lütfen önce sol menüden 'Dokümanları Yeniden Yükle' butonuna tıklayın.")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "⚠️ Vektör veritabanı boş! Lütfen önce sol menüden 'Dokümanları Yeniden Yükle' butonuna tıklayın."
                })
        elif st.session_state.rag_chain is None:
            with st.chat_message("assistant"):
                st.error("❌ RAG sistemi başlatılamadı.")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "❌ RAG sistemi başlatılamadı."
                })
        else:
            with st.chat_message("assistant"):
                with st.spinner("🤔 Yanıtlanıyor..."):
                    try:
                        result = st.session_state.rag_chain.query(prompt)
                        answer = result["answer"]
                        sources = result["sources"]

                        st.markdown(answer)
                        if sources:
                            sources_text = "📚 **Kaynaklar:** " + ", ".join(sources)
                            st.caption(sources_text)

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources,
                        })
                    except Exception as e:
                        error_msg = f"❌ Hata: {e}"
                        st.error(error_msg)
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": error_msg,
                        })

    # İlk mesaj yoksa hoş geldin mesajı
    if len(st.session_state.messages) == 0:
        with st.chat_message("assistant"):
            welcome = """👋 **Merhaba! Ben TrRAG Asistan.**

Şirket dokümanlarınıza dayanarak sorularınızı cevaplıyorum.

**Başlamak için:**
1. 📁 `./docs` dizinine dokümanlarınızı (PDF, DOCX, TXT) koyun
2. 🔄 Sol menüden **"Dokümanları Yeniden Yükle"** butonuna tıklayın
3. 💬 Aşağıdan sorularınızı sorun!
            """
            st.markdown(welcome)


if __name__ == "__main__":
    main()