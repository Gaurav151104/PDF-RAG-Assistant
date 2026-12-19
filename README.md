# 📚 PDF RAG Assistant

Upload PDFs and ask questions about them. Answers come **only from your documents**, and each one shows the pages it was drawn from.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=flat&logo=langchain&logoColor=white)
![Chroma](https://img.shields.io/badge/Vector%20DB-Chroma-FF6446?style=flat)
![Groq](https://img.shields.io/badge/LLM-Groq-00A67E?style=flat)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

![PDF RAG Assistant with a document loaded](docs/app-screenshot.png)

## How it works

```mermaid
flowchart LR
    A[PDFs] --> B[Split into chunks]
    B --> C[Embed with MiniLM]
    C --> D[(Chroma, in memory)]
    Q[Question] --> E[MMR retrieval]
    D --> E
    E -->|top 4 chunks| F[Groq LLM]
    F --> G[Answer + page sources]
```

| Step | Setting |
|---|---|
| Chunking | 1,000 characters with a 200-character overlap |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2`, runs locally |
| Vector store | Chroma, in memory |
| Retrieval | MMR: picks 4 varied chunks from the 12 closest |
| Language model | `openai/gpt-oss-20b` on Groq, temperature 0 |

## Features

- **Grounded answers:** the model is told to use only the retrieved text, and to say "I could not find the answer in the document" when it isn't there.
- **Page-level sources:** every answer lists the file, page number and a text snippet.
- **Multiple PDFs** in one session, up to 30 MB in total.
- **Indexes once:** documents are embedded again only when the uploaded files change, not on every question.
- **No stored documents:** the index lives in memory and nothing is kept on disk.

## Project structure

```
├── app.py                  # Streamlit interface
├── rag/
│   └── pipeline.py         # Load, split, embed, retrieve and answer
├── tests/
│   └── test_pipeline.py    # Offline tests, no API key needed
├── .streamlit/config.toml
├── .env.example
└── requirements.txt
```

## Run it

```bash
git clone https://github.com/Gaurav151104/PDF-RAG-Assistant.git
cd PDF-RAG-Assistant
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your [Groq API key](https://console.groq.com/keys), then:

```bash
streamlit run app.py
```

The first run downloads the embedding model (about 90 MB).

## Tests

```bash
python -m unittest discover -s tests
```

They check page counting, that answers use and cite the right page, that the index is reused, and that PDFs without text are rejected.

## Limitations

- Scanned PDFs don't work, because there is no OCR.
- Each question is answered on its own; earlier messages aren't sent to the model.
- Retrieved text is sent to Groq to generate the answer, so avoid confidential documents.

## Author

**Gaurav Nalavade** · [GitHub](https://github.com/Gaurav151104)
