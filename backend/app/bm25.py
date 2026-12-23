"""Shared Vietnamese segmentation for sparse indexing and lookup."""
import re
import unicodedata

from qdrant_client import models


BM25_VECTOR_NAME = "bm25"
BM25_SCHEMA = "bm25_vi_underthesea_9.5.0_v2"
_DOCUMENT_NUMBER = re.compile(r"\b\d+/(?:\d{4}/)?[a-z][a-z0-9-]*\b")

BM25_OPTIONS = {
    "k": 1.2,
    "b": 0.75,
    "avg_len": 256.0,
    "tokenizer": "whitespace",
    "lowercase": False,
    "ascii_folding": False,
    "stemmer": {"type": "none"},
    "stopwords": {},
}


def vietnamese_terms(text: str) -> list[str]:
    from underthesea import word_tokenize

    normalized = " ".join(unicodedata.normalize("NFC", text).casefold().split())
    terms = []
    # Keep statute identifiers intact even when the word segmenter splits slashes.
    for part in re.split(f"({_DOCUMENT_NUMBER.pattern})", normalized):
        if _DOCUMENT_NUMBER.fullmatch(part):
            terms.append(part)
        elif part.strip():
            for token in word_tokenize(part.strip()):
                words = re.findall(r"[^\W_]+", token)
                if words:
                    terms.append("_".join(words))
    return terms


def bm25_document(text: str) -> models.Document:
    terms = vietnamese_terms(text)
    if not terms:
        raise ValueError("Nội dung BM25 không được rỗng.")
    return models.Document(text=" ".join(terms), model="qdrant/bm25", options=dict(BM25_OPTIONS))
