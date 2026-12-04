import io

from chatapp import (
    get_api_error_message,
    get_pdf_documents,
    get_text_chunks,
)


class UploadedPdf:
    def __init__(self, path):
        self.name = path.name
        with path.open("rb") as source:
            self.file = io.BytesIO(source.read())

    def tell(self):
        return self.file.tell()

    def seek(self, offset, whence=0):
        return self.file.seek(offset, whence)

    def read(self, size=-1):
        return self.file.read(size)


def test_pdf_extraction_preserves_source_metadata(pdf_path):
    uploaded_pdf = UploadedPdf(pdf_path)

    documents = get_pdf_documents([uploaded_pdf])

    assert documents
    assert documents[0].metadata["source"] == pdf_path.name
    assert documents[0].metadata["page"] == 1


def test_text_chunks_preserve_source_metadata(pdf_path):
    uploaded_pdf = UploadedPdf(pdf_path)

    chunks = get_text_chunks(get_pdf_documents([uploaded_pdf]))

    assert chunks
    assert chunks[0].metadata["source"] == pdf_path.name
    assert isinstance(chunks[0].metadata["page"], int)
    assert chunks[0].page_content.strip()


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
