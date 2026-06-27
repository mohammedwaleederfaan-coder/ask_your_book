import streamlit as st
import tempfile
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama

st.set_page_config(page_title="📚 Ask Your Book", layout="wide")
st.title("📚 Ask Any Book - RAG with Llama3")

# ---- Cache the embedding model so it doesn't reload every rerun ----
@st.cache_resource
def load_embedding_model():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

embedding_model = load_embedding_model()

# ---- Cache the LLM too ----
@st.cache_resource
def load_llm():
    return Ollama(model="llama3")

llm = load_llm()

# ---- Initialize session_state to keep the vector db between reruns ----
if "db" not in st.session_state:
    st.session_state.db = None
if "messages" not in st.session_state:
    st.session_state.messages = []

# ---- File uploader (any PDF book) ----
uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file is not None and st.session_state.db is None:
    with st.spinner("Loading..."):
        # PyPDFLoader needs a real file path, so we save the uploaded bytes to a temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            tmp_path = tmp_file.name

        loader = PyPDFLoader(tmp_path)
        raw_pdf_pages = loader.load()

        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        docs = text_splitter.split_documents(raw_pdf_pages)

        st.session_state.db = FAISS.from_documents(docs, embedding_model)

        os.remove(tmp_path)  # نمسح الملف المؤقت بعد ما خلصنا منه

    st.success("Finish processing")

# ---- RAG function (same logic as your original code) ----
def ask_pdf_rag(user_question):
    retrieved_docs = st.session_state.db.similarity_search(user_question, k=3)
    context = "\n---\n".join([doc.page_content for doc in retrieved_docs])

    prompt = f"""
    You are a professional research assistant analyzing a document.
    Answer the user's question based strictly on the extracted document context provided below.
    If the context does not contain enough details to answer, state clearly that the document doesn't mention it.

    Context from PDF:
    {context}

    Question:
    {user_question}

    Answer:
    """
    return llm.invoke(prompt)

# ---- Chat interface ----
if st.session_state.db is not None:
    user_question = st.chat_input("your question...")

    if user_question:
        st.session_state.messages.append(("user", user_question))
        with st.spinner("search on result"):
            answer = ask_pdf_rag(user_question)
        st.session_state.messages.append(("assistant", answer))

    for role, msg in st.session_state.messages:
        with st.chat_message(role):
            st.write(msg)
else:
    st.info("Upload the book first")