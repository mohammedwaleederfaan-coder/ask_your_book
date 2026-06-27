# 📚 Ask Your Book — RAG Chatbot with Llama 3 & Streamlit

A local Retrieval-Augmented Generation (RAG) app that lets you upload **any PDF book** and ask questions about its content in natural language — powered by **Llama 3** (via Ollama) and **LangChain**.

No OpenAI API key needed. Everything runs locally on your machine.

---

## 🚀 Features

- 📂 Upload any PDF and chat with it instantly
- 🧠 Local embeddings using `sentence-transformers/all-MiniLM-L6-v2`
- ⚡ FAISS vector store for fast semantic search
- 🦙 Local LLM inference with **Llama 3** via **Ollama** (100% offline, no API costs)
- 💬 Persistent chat history with `st.session_state`
- 🔒 Strict context-based answers — the model says clearly when the document doesn't contain the answer (reduces hallucination)

---

## 🛠️ Tech Stack

| Component | Tool |
|---|---|
| LLM | Llama 3 (Ollama) |
| Framework | LangChain |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Vector DB | FAISS |
| PDF Parsing | PyPDFLoader |
| UI | Streamlit |

---

## ⚙️ How It Works

1. **Upload** a PDF book through the Streamlit interface
2. The PDF is **chunked** into overlapping segments (`chunk_size=500`, `overlap=50`) for better context retrieval
3. Each chunk is converted into a **vector embedding** and stored in a FAISS index
4. When you ask a question, the app retrieves the **top 3 most relevant chunks**
5. Those chunks + your question are sent to **Llama 3**, which answers strictly based on the retrieved context

```
PDF → Chunking → Embeddings → FAISS Vector Store
                                      ↓
User Question → Similarity Search → Top-K Chunks → Llama 3 → Answer
```

---

## 📦 Installation

```bash
pip install streamlit langchain langchain-community langchain-huggingface langchain-text-splitters faiss-cpu pypdf
```

You'll also need [Ollama](https://ollama.com) installed locally with the Llama 3 model pulled:

```bash
ollama pull llama3
```

---

## ▶️ Running the App

```bash
streamlit run app.py
```

Then open your browser, upload a PDF, and start asking questions!

---

## 📝 Example

> **Question:** "Can you talk about embeddings?"
>
> **Answer:** *(Generated strictly from the retrieved context of the uploaded book — no hallucinated content)*

---

## 🔮 Future Improvements

- [ ] Support multiple uploaded books in the same session
- [ ] Add source page numbers / citations in the answer
- [ ] Streaming token-by-token responses
- [ ] Swap FAISS for a persistent vector DB (e.g. Chroma) to avoid re-embedding on every session
- [ ] Add a "Reset" button to clear the current book and start fresh

---

## 👤 Author

**Mohammed Waleed**
AI/ML Engineer (NLP focus) | Computer Science Graduate, Tanta University

- GitHub: [mohammedwaleederfaan-coder](https://github.com/mohammedwaleederfaan-coder)
- LinkedIn: [mohammed-waleed-0065b9409](https://www.linkedin.com/in/mohammed-waleed-0065b9409)
