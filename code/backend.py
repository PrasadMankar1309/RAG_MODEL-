# backend.py
#
# Backend logic for the Sanskrit RAG system.
# This file contains:
# - Text loading (TXT, DOCX, PDF)
# - Basic Sanskrit text cleaning
# - Text chunking
# - TF-IDF retriever (CPU-friendly)
# - Simple answer generator
# - RAGPipeline class (main entry point)
#

import os
import re

from typing import List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ------------------------------------------------------------
# Text Cleanup
# ------------------------------------------------------------

def clean_text(text: str) -> str:
    """Basic Sanskrit/Devanagari text cleaning."""
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", text)
    return text.strip()


# ------------------------------------------------------------
# Chunking
# ------------------------------------------------------------
DEFAULT_CHUNK = 400     # characters
DEFAULT_OVERLAP = 40    # characters


def chunk_text(text: str,
               chunk_size: int = DEFAULT_CHUNK,
               overlap: int = DEFAULT_OVERLAP) -> List[str]:
    """
    Breaks long text into overlapping chunks that can be indexed.
    """
    chunks = []
    start = 0
    length = len(text)

    while start < length:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        # Move pointer with overlap
        start = end - overlap

    return chunks


# ------------------------------------------------------------
# File Loaders (TXT, DOCX, PDF)
# ------------------------------------------------------------

def load_text_from_file(path: str) -> str:
    """
    Reads text content from TXT, DOCX, or PDF file.
    """
    path = str(path).lower()

    # TXT
    if path.endswith(".txt"):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    # DOCX
    if path.endswith(".docx"):
        from docx import Document
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs)

    # PDF
    if path.endswith(".pdf"):
        try:
            from pdfminer.high_level import extract_text
            return extract_text(path)
        except Exception:
            return ""

    return ""


# ------------------------------------------------------------
# Retriever (TF-IDF)
# ------------------------------------------------------------

class Retriever:
    """
    TF-IDF based retriever, fast and CPU-friendly.
    """

    def __init__(self):
        self.vectorizer = None
        self.matrix = None
        self.chunks = []

    def build(self, chunks: List[str]):
        """
        Build TF-IDF index from text chunks.
        """
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 3),
            min_df=1
        )
        self.matrix = self.vectorizer.fit_transform(chunks)

    def retrieve(self, query: str, top_k: int = 3):
        """
        Returns top_k most similar chunks (index, score).
        """
        if self.vectorizer is None:
            return []

        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        idxs = scores.argsort()[::-1][:top_k]

        return [(int(i), float(scores[i])) for i in idxs]


# ------------------------------------------------------------
# Simple Generator (no LLM)
# ------------------------------------------------------------

def simple_generator(question: str, contexts: List[str]) -> str:
    """
    Simple answer generator:
    Combines question + retrieved contexts.
    """
    if not contexts:
        return "दुःखितोऽस्मि । सन्दर्भः न लभ्यते ।"

    answer = f"प्रश्नः: {question}\n\n"
    answer += "सन्दर्भः:\n"

    for c in contexts:
        answer += f"- {c}\n\n"

    answer += "उत्तरः:\n"
    answer += contexts[0]  # Return the best context

    return answer


# ------------------------------------------------------------
# RAG Pipeline (Main Class)
# ------------------------------------------------------------

class RAGPipeline:
    """
    Main RAG pipeline:
    - Load + preprocess documents
    - Chunk them
    - Build TF-IDF retriever
    - Answer a question
    """

    def __init__(self):
        self.retriever = Retriever()

    def ingest_documents(self, files: List[str]) -> int:
        """
        Loads all documents and builds TF-IDF index.
        Returns total number of chunks.
        """
        all_chunks = []

        for p in files:
            raw = load_text_from_file(p)
            cleaned = clean_text(raw)
            chunks = chunk_text(cleaned)
            all_chunks.extend(chunks)

        # Build TF-IDF index
        self.retriever.build(all_chunks)
        return len(all_chunks)

    def answer_question(self, question: str, top_k: int = 3):
        """
        Retrieve top-k chunks and return:
        - list of (chunk_text, score)
        - generated answer string
        """
        hits = self.retriever.retrieve(question, top_k=top_k)
        chunks = [self.retriever.chunks[idx] for idx, _ in hits]

        # Generate answer from retrieved chunks
        generated = simple_generator(question, chunks)

        # Format return as expected by UI
        result = []
        for (idx, score) in hits:
            result.append((self.retriever.chunks[idx], score))

        return result, generated
