# TrRagSystem - Türkçe RAG Sistemi

Şirket dokümanlarından soru-cevap yapabilen, Türkçe RAG (Retrieval-Augmented Generation) tabanlı chatbot.

## Özellikler

- Türkçe dokümanları otomatik işleme
- PDF, DOCX, TXT dosya formatı desteği
- Vektör veritabanı ile semantik arama
- Modern web arayüzü
- Kolay kurulum ve kullanım

## Gereksinimler

- Python 3.10+
- Ollama (yerel LLM için) veya OpenAI API anahtarı

## Kurulum

```bash
# Projeyi klonla
git clone https://github.com/TahaArslan67/TrRagSystem.git
cd TrRagSystem

# Sanal ortam oluştur
python -m venv venv
source venv/bin/activate  # Linux/Mac
# veya
venv\Scripts\activate  # Windows

# Bağımlılıkları yükle
pip install -r requirements.txt

# Ollama'yı kur ve modeli indir (opsiyonel - yerel kullanım için)
# https://ollama.ai adresinden Ollama'yı indir
# ollama pull gemma:2b-turkish  # veya başka bir Türkçe model
```

## Kullanım

```bash
# Dokümanları yükle
python scripts/load_documents.py --docs ./docs

# Uygulamayı başlat
streamlit run app.py
```

## Proje Yapısı

```
TrRagSystem/
├── app.py                  # Ana uygulama (Streamlit UI)
├── requirements.txt        # Bağımlılıklar
├── .env.example           # Örnek çevre değişkenleri
├── scripts/
│   ├── load_documents.py  # Doküman yükleme
│   └── query.py           # Sorgu yardımcısı
├── src/
│   ├── __init__.py
│   ├── document_loader.py # Doküman işleme
│   ├── embeddings.py      # Embedding modeli
│   ├── vector_store.py    # Vektör veritabanı
│   ├── rag_chain.py       # RAG zinciri
│   └── config.py          # Yapılandırma
├── docs/                  # Yüklenecek dokümanlar
├── data/                  # Vektör veritabanı depolama
└── README.md