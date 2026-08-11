import pytest
from data.chunker import WordBoundaryChunker

def test_document_chunker_basic():
    chunker = WordBoundaryChunker(chunk_size=20, overlap=5)
    documents = [
        {"filename": "test.txt", "text": "This is a simple test document for testing chunks."}
    ]
    chunks = chunker.create_chunks(documents)
    
    assert len(chunks) > 1
    assert chunks[0]["filename"] == "test.txt"
    assert "This is a simple" in chunks[0]["text"]

