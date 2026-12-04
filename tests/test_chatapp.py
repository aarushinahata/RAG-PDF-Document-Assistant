from chatapp import (
    get_api_error_message,
    format_retrieved_context,
    get_text_chunks,
)
from langchain_core.documents import Document


def test_text_chunks_preserve_source_metadata():
    documents = [
        Document(
            page_content="A sample PDF page with enough text for chunking.",
            metadata={"source": "sample.pdf", "page": 1},
        )
    ]

    chunks = get_text_chunks(documents)

    assert chunks
    assert chunks[0].metadata["source"] == "sample.pdf"
    assert chunks[0].metadata["page"] == 1
    assert chunks[0].page_content.strip()


def test_retrieved_context_includes_source_page_and_text():
    document = Document(
        page_content="The document explains retrieval-augmented generation.",
        metadata={"source": "research.pdf", "page": 7},
    )

    context = format_retrieved_context([document])

    assert "[Source: research.pdf, page 7]" in context
    assert document.page_content in context


def test_quota_error_has_user_facing_message():
    message = get_api_error_message(
        "429 RESOURCE_EXHAUSTED: embed_content quota exceeded"
    )

    assert "quota" in message.lower()
    assert "wait" in message.lower()


def test_authentication_error_has_key_message():
    message = get_api_error_message("403 API_KEY_INVALID")

    assert "GOOGLE_API_KEY" in message


def test_unknown_provider_error_has_fallback_message():
    message = get_api_error_message("unexpected provider failure")

    assert "please try again later" in message.lower()
