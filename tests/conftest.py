from pathlib import Path

import pytest


@pytest.fixture
def pdf_path():
    return Path(__file__).parents[1] / "docs" / "Understanding LLMs.pdf"
