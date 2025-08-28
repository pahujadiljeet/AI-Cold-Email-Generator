# 📧 AI-Powered Cold Email Generator with ChromaDB & LangChain & Streamlit

An AI-powered Cold Email Generator that creates personalized job application emails using LLaMA (Groq API), LangChain, and ChromaDB, deployed with Streamlit.

The tool automates tailored email creation by analyzing job descriptions and matching them with relevant portfolio details stored in ChromaDB.

---

## ✨ Features
- Paste a **job description** and get a **customized cold email** (subject + body).
- **RAG**: Pulls top‑K portfolio snippets from your local `./portfolio` folder.
- **Streamlit UI** with tone/length controls and copy/download.
- Local, free **HuggingFace** embeddings (`all-MiniLM-L6-v2`) — no GPU required.
- Works with **Groq** models (e.g., `llama3-70b-8192`).

---

## 🧰 Tech Stack
- **LLM**: Groq (Llama)
- **Framework**: LangChain (ChatGroq, LCEL)
- **Vector DB**: ChromaDB (persistent)
- **Embeddings**: sentence-transformers (HuggingFace)
- **UI**: Streamlit

---

## 🚀 Quickstart

1) **Create a Python env** (recommended):
```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
python -m venv .venv && source venv/bin/activate   # Mac/Linux
pip install -r requirements.txt
```

2) **Add your Groq API key**  
- Copy `.env.example` to `.env` and set `GROQ_API_KEY`.
- Optionally change `GROQ_MODEL` (e.g., `llama3-70b-8192`) and `CHROMA_PERSIST_DIR`.

3) **Add your portfolio content**  
Place `.txt`, `.md`, and/or `.pdf` files into the `./portfolio` folder.

4) **Build the vector index** (first time or after adding docs):
```bash
python ingest.py --input_dir ./portfolio --chroma_dir ./data/chroma
```

5) **Run the Streamlit app**:
```bash
streamlit run app.py
```

Open the local URL shown by Streamlit and paste a job description to generate the email.

---

## 📝 Notes
- If the model name changes or is unavailable in your Groq account, update it in `.env` or in the sidebar in the app.
- For better matches, keep portfolio bullets concrete (metrics, tools, outcomes).
- You can switch embedding models by passing `--embed_model` to `ingest.py`.

---

## 📦 Project Structure
```
cold-email-groq/
├── app.py
├── ingest.py
├── utils.py
├── requirements.txt
├── .env.example
├── data/
│   └── chroma/               # created after ingestion
└── portfolio/
    ├── portfolio.md
    └── resume.txt
```

---

## 🎥 Demo Video

Check out the demo of the AI-powered Cold Email Generator:

[![Watch Demo](https://img.youtube.com/vi/o0uBa9wT5Ic/0.jpg)](https://youtu.be/o0uBa9wT5Ic)

*Click the image to watch the full demo video on YouTube.*


## 🖥️ Usage

- Paste the job description into the text area.

- Select email style (formal/friendly/short/detailed).

- The app will:

    - Query your portfolio data from ChromaDB

    - Generate a personalized cold email using LLaMA (Groq API)

- Copy or download the generated email.

## 🤝 Contributing

- Contributions are welcome! Please fork the repo and create a PR with improvements.

## ❓FAQ
**Is OpenAI used anywhere?** No. We use `langchain-groq` + Groq Cloud models.  
**Where are my documents stored?** Locally in Chroma under `./data/chroma`.  
**Can I add PDFs?** Yes, via `ingest.py` (uses PyPDF).  
**Multi‑language?** Works best in English; Llama can handle many languages, so feel free to try Urdu as well.
