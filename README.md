# RAG PDF Document Assistant

An AI-powered Streamlit application for asking questions about multiple PDF documents. The app extracts PDF text, creates overlapping text chunks, holds embeddings in a per-session in-memory FAISS index, and uses Google Gemini with retrieved context to generate grounded answers.

**Live demo:** https://rag-pdf-document-assistant.streamlit.app/

**Repository:** [RAG-PDF-Document-Assistant](https://github.com/aarushinahata/RAG-PDF-Document-Assistant)

## Features

- Upload and process multiple PDF files
- Extract text from every PDF page
- Split document text into overlapping chunks
- Generate embeddings with Google Gemini
- Retrieve relevant context using FAISS similarity search
- Generate answers with Google Gemini through LangChain
- Use a Streamlit interface for document processing and chat
- Maintain chat history during the browser session
- Provide a clear-chat action
- Return an explicit message when an answer is not available in the uploaded context
- Display the uploaded PDF filename and page number for retrieved sources
- Include source page metadata in the model context for page-location questions
- Show user-facing messages for API authentication, quota, timeout, and provider errors
- Show a simple getting-started panel with example questions

## How It Works

![Multi-PDF Chat Agent architecture](img/Architecture.jpg)

1. Users upload one or more PDF documents.
2. The application extracts text using `PyPDF2`.
3. Text is split into chunks with `RecursiveCharacterTextSplitter`.
4. Gemini embeddings are generated and stored in an in-memory FAISS index for the current session.
5. A user question retrieves the most relevant text chunks.
6. LangChain passes the retrieved context and question to Gemini.
7. The application displays the generated response in Streamlit.

## Tech Stack

- Python
- Streamlit
- LangChain
- Google Gemini API
- FAISS
- PyPDF2
- python-dotenv

## Project Structure

```text
.
|-- chatapp.py
|-- requirements.txt
|-- .env.example
|-- img/
|-- LICENSE
`-- README.md
```

## Prerequisites

- Python 3.10 or newer
- A Google Gemini API key

## Local Setup

Clone the repository:

```bash
git clone https://github.com/aarushinahata/RAG-PDF-Document-Assistant.git
cd RAG-PDF-Document-Assistant
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Create a local environment file:

```bash
copy .env.example .env
```

Replace `your_google_api_key_here` in `.env` with a valid Gemini API key.

Start the application:

```bash
streamlit run chatapp.py
```

Open `http://localhost:8501` in a browser.

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub.
2. Open Streamlit Community Cloud and create a new app.
3. Select this repository and set the main file to `chatapp.py`.
4. In **App settings → Secrets**, add:

   ```toml
   GOOGLE_API_KEY = "your_google_api_key"
   ```

5. Deploy the app. The app reads `GOOGLE_API_KEY` from Streamlit Secrets in the cloud and from `.env` locally.

## Run with Docker

Build the image:

```bash
docker build -t multi-pdf-chat-agent .
```

Run the container:

```bash
docker run --name multi-pdf-chat-agent -p 8501:8501 --env-file .env multi-pdf-chat-agent
```

Open `http://localhost:8501` in a browser. Docker reads the Gemini key from `.env`, which is excluded from both Git and the image.

## Run Tests

Install the project dependencies, including pytest:

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q
```

The tests cover text chunk source metadata and Gemini API error messages.

## Usage

1. Upload one or more PDF documents in the sidebar.
2. Select **Process documents**.
3. Wait until the session-only FAISS index is created.
4. Enter a question in the main text field.
5. Review the answer generated from the retrieved PDF context.
6. Select **Clear documents** to remove the PDF index from this session.

Example questions:

- What are the main topics covered in these documents?
- Summarize the key findings.
- Which document discusses transformers or large language models?

## Security

- Never commit a `.env` file or API key.
- Revoke and replace any API key that may have been exposed.
- Processed PDFs and their FAISS index are held in the current Streamlit session and are not shared across users.
- Use **Clear documents** to remove the current session's index before leaving.
- Uploaded documents should not contain secrets or confidential information.

## Limitations

- Answers are limited to information successfully extracted from uploaded PDFs.
- Scanned PDFs require OCR to become searchable.
- The in-memory FAISS index is temporary and is lost when the Streamlit session ends or the app restarts.
- Any legacy shared FAISS index files are removed when the updated app starts.
- A new Gemini API key and quota are required for embedding and chat operations.

## Planned Improvements

- Add streaming responses
- Add retrieval and answer evaluation tests
- Support persistent vector storage
- Add authentication and usage limits
