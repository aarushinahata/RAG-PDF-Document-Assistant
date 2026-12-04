import os

import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PyPDF2 import PdfReader
from langchain_core.documents import Document
from google.genai.errors import APIError

load_dotenv()

EMBEDDING_MODEL = "models/gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"
LEGACY_FAISS_INDEX_DIR = "faiss_index"


def get_pdf_documents(pdf_docs):
    """Extract text from PDFs while retaining source filename and page metadata."""
    documents = []
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page_number, page in enumerate(pdf_reader.pages, start=1):
            page_text = page.extract_text()
            if page_text:
                documents.append(
                    Document(
                        page_content=page_text,
                        metadata={
                            "source": getattr(pdf, "name", "Uploaded PDF"),
                            "page": page_number,
                        },
                    )
                )
    return documents


def get_text_chunks(documents):
    """Split extracted PDF documents into overlapping chunks for embedding."""
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=500)
    return text_splitter.split_documents(documents)


@st.cache_resource
def get_embeddings():
    """Return a cached Gemini embeddings client."""
    return GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL)


def get_vector_store(text_chunks):
    """Create a FAISS vector index for the current Streamlit session."""
    return FAISS.from_documents(text_chunks, embedding=get_embeddings())


def clear_legacy_faiss_index():
    """Delete the old shared FAISS files so previously uploaded PDFs are discarded."""
    for filename in ("index.faiss", "index.pkl"):
        index_path = os.path.join(LEGACY_FAISS_INDEX_DIR, filename)
        if os.path.isfile(index_path):
            os.remove(index_path)


def get_api_error_message(error):
    """Convert provider failures into concise, safe UI messages."""
    error_text = str(error).lower()
    if "429" in error_text or "resource_exhausted" in error_text:
        return "Gemini quota was exceeded or temporarily unavailable. Please wait and try again."
    if "401" in error_text or "403" in error_text or "api key" in error_text:
        return "Gemini authentication failed. Check your GOOGLE_API_KEY."
    if "timeout" in error_text or "timed out" in error_text:
        return "Gemini timed out. Please try again."
    return "Gemini could not process the request. Please try again later."


def format_retrieved_context(documents):
    """Include source locations so the model can answer page-reference questions."""
    context_parts = []
    for doc in documents:
        source = doc.metadata.get("source", "Uploaded PDF")
        page = doc.metadata.get("page")
        location = f"{source}, page {page}" if page else source
        context_parts.append(f"[Source: {location}]\n{doc.page_content}")
    return "\n\n".join(context_parts)


@st.cache_resource
def get_conversational_chain():
    """Build the RAG prompt and Gemini chat chain."""
    prompt_template = """
    Answer using only the provided context. Each excerpt starts with a source filename
    and page number. Use those labels when asked where information appears, and never
    invent a source or page. If the answer is not in the context, say
    "answer is not available in the context".

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    model = ChatGoogleGenerativeAI(model=CHAT_MODEL, temperature=0.3)
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    return prompt | model | StrOutputParser()


def user_input(user_question):
    """Retrieve matching chunks from FAISS and generate an answer."""
    vector_store = st.session_state.get("vector_store")
    if vector_store is None:
        return "Please upload and process at least one PDF file first.", []

    docs = vector_store.similarity_search(user_question)
    context = format_retrieved_context(docs)

    chain = get_conversational_chain()
    try:
        with st.spinner("Generating answer..."):
            response_text = chain.invoke({"context": context, "question": user_question})
    except (GoogleGenerativeAIError, APIError) as error:
        return get_api_error_message(error), []

    sources = []
    for doc in docs:
        source = doc.metadata.get("source", "Uploaded PDF")
        page = doc.metadata.get("page")
        source_label = f"{source}, page {page}" if page else source
        if source_label not in sources:
            sources.append(source_label)
    return response_text, sources


def clear_chat_history():
    """Clear all chat messages while preserving the processed PDF index."""
    st.session_state.messages = []


def clear_documents():
    """Remove processed documents and chat from the current session."""
    st.session_state.vector_store = None
    st.session_state.document_sources = []
    clear_chat_history()


def main():
    st.set_page_config(
        page_title="RAG PDF Document Assistant",
        page_icon=":material/description:",
    )
    clear_legacy_faiss_index()
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("vector_store", None)
    st.session_state.setdefault("document_sources", [])

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        api_key = st.secrets.get("GOOGLE_API_KEY")
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key

    if not api_key:
        st.error(
            "GOOGLE_API_KEY is missing. Add it to local .env or Streamlit Secrets.",
        )
        st.stop()

    with st.sidebar:
        st.image(
            "img/Robot.jpg",
            alt="Robot assistant illustration",
            width=140,
        )
        st.title("Your documents", icon=":material/folder_open:")
        st.caption("Upload PDFs and process them before asking questions.")
        pdf_docs = st.file_uploader(
            "Upload PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if pdf_docs:
            st.caption(f"{len(pdf_docs)} PDF file(s) selected")
        if st.button(
            "Process documents",
            icon=":material/auto_awesome:",
            type="primary",
            width="stretch",
        ):
            if not pdf_docs:
                st.warning("Please upload at least one PDF file.")
            else:
                with st.spinner("Processing PDFs and building search index..."):
                    documents = get_pdf_documents(pdf_docs)
                    if not documents:
                        st.warning("No extractable text found in the uploaded PDF(s).")
                    else:
                        text_chunks = get_text_chunks(documents)
                        try:
                            vector_store = get_vector_store(text_chunks)
                        except (GoogleGenerativeAIError, APIError) as error:
                            st.error(get_api_error_message(error), icon=":material/error:")
                        else:
                            st.session_state.vector_store = vector_store
                            st.session_state.document_sources = list(
                                dict.fromkeys(
                                    doc.metadata["source"] for doc in documents
                                )
                            )
                            clear_chat_history()
                            st.success("Documents processed. You can start chatting.")

        index_ready = st.session_state.vector_store is not None
        if index_ready:
            st.caption(
                f"{len(st.session_state.document_sources)} document(s) loaded for this session"
            )
        st.button(
            "Clear documents",
            icon=":material/delete_forever:",
            on_click=clear_documents,
            disabled=not index_ready,
            width="stretch",
        )
        st.button(
            "Clear chat",
            icon=":material/delete:",
            on_click=clear_chat_history,
            disabled=not st.session_state.messages,
            width="stretch",
        )
        st.caption("Powered by Gemini, LangChain, and FAISS")

    st.title("RAG PDF Document Assistant", icon=":material/description:")
    st.caption(
        "Upload your PDFs, ask questions in natural language, and get answers "
        "grounded in your documents."
    )
    st.link_button(
        "View project on GitHub",
        "https://github.com/aarushinahata/RAG-PDF-Document-Assistant",
        icon=":material/code:",
    )

    index_ready = st.session_state.vector_store is not None
    if index_ready:
        st.badge("Documents ready", icon=":material/check_circle:", color="green")
    else:
        st.badge("Upload PDFs to get started", icon=":material/upload_file:")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("sources"):
                st.markdown("**Sources**")
                for source_label in message["sources"]:
                    st.caption(source_label)

    if not st.session_state.messages:
        with st.container(border=True):
            st.subheader(
                "Your documents are ready" if index_ready else "Start with your PDFs",
                icon=":material/auto_awesome:",
            )
            if index_ready:
                st.write("Ask a question below. Answers include document and page references.")
            else:
                st.write(
                    "Upload one or more PDF files in the sidebar, then process them "
                    "to start asking questions."
                )

            st.markdown("**Try asking**")
            sample_columns = st.columns(3)
            sample_questions = (
                "What are the main ideas?",
                "Summarize the key findings.",
                "On which pages does [topic] appear?",
            )
            for column, question in zip(sample_columns, sample_questions):
                with column.container(border=True, height="stretch"):
                    st.caption(question)

    user_question = st.chat_input(
        placeholder="Ask a question about your PDFs",
        disabled=not index_ready,
    )

    if user_question:
        st.session_state.messages.append({"role": "user", "content": user_question, "sources": []})
        with st.chat_message("user"):
            st.markdown(user_question)

        response_text, sources = user_input(user_question)
        st.session_state.messages.append(
            {"role": "assistant", "content": response_text, "sources": sources}
        )
        with st.chat_message("assistant"):
            st.markdown(response_text)
            if sources:
                st.markdown("**Sources**")
                for source_label in sources:
                    st.caption(source_label)


if __name__ == "__main__":
    main()
