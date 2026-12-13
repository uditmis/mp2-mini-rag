"""MP2 · Mini-RAG — Ask Your Documents
=====================================

An end-to-end retrieval-augmented generation pipeline over five Sherlock Holmes
story summaries, built directly on the `openai` and `qdrant-client` libraries
(no LangChain / LlamaIndex).

Pipeline:
    corpus/*.txt  →  chunks  →  embeddings  →  Qdrant
                                                  ↓
                              question  →  retrieve  →  answer + citations

Usage:
    pip install -r requirements.txt
    source .env                 # or rely on python-dotenv (loaded below)
    python mp2_rag.py ingest    # builds the collection (run once)
    python mp2_rag.py ask       # interactive Q&A loop
    python mp2_rag.py validate  # runs data/predefined_questions.jsonl (+ learner questions)
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

try:  # Optional: lets the script read .env directly (handles `export KEY=...` lines too).
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ─── Configuration ──────────────────────────────────────────────────────

CORPUS_DIR        = Path(__file__).parent / "corpus"
DATA_DIR          = Path(__file__).parent / "data"
COLLECTION_NAME   = "mp2_sherlock"
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
CHAT_MODEL        = "gpt-4o-mini"
TARGET_CHUNK_SIZE = 500   # characters
CHUNK_OVERLAP     = 80    # characters
MAX_HEADER_LEN    = 60    # a line shorter than this with no end punctuation is a section header

LOCAL_QDRANT_PATH = Path(__file__).parent / ".qdrant_local"

# OpenAI() reads OPENAI_API_KEY, and OPENAI_BASE_URL if set (e.g. a course proxy).
openai = OpenAI()

# Use a Qdrant server when QDRANT_URL is set; otherwise fall back to Qdrant's
# embedded local mode, persisted on disk so `ingest` and `validate` share data.
if os.environ.get("QDRANT_URL"):
    qdrant = QdrantClient(
        url=os.environ["QDRANT_URL"],
        api_key=os.environ.get("QDRANT_API_KEY"),
    )
else:
    qdrant = QdrantClient(path=str(LOCAL_QDRANT_PATH))


# ─── Step 1: Load the corpus ────────────────────────────────────────────

def load_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """Read every .txt file in `corpus_dir`.

    Returns one dict per file with:
      source – the filename (used as the citation key by the validator)
      title  – the first non-empty line (the story title)
      text   – the full file content
    """
    docs = []
    for path in sorted(corpus_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        title = next((line.strip() for line in text.splitlines() if line.strip()), path.stem)
        docs.append({"source": path.name, "title": title, "text": text})
    return docs


# ─── Step 2: Chunk each document ────────────────────────────────────────

def _is_section_header(paragraph: str) -> bool:
    """Heuristic: a short single line with no terminal punctuation is a header."""
    return (
        "\n" not in paragraph
        and len(paragraph) <= MAX_HEADER_LEN
        and not paragraph.endswith((".", "!", "?", ":", '"', "”"))
    )


def _split_sentences(paragraph: str) -> list[str]:
    """Split a paragraph into sentences on ., ! or ? followed by whitespace."""
    return [s for s in re.split(r"(?:(?<=[.!?])|(?<=[.!?][\"”]))\s+", paragraph) if s]


def _tail_overlap(text: str, max_chars: int) -> str:
    """Return the last whole sentences of `text` that fit within `max_chars`.

    Using whole sentences (rather than a raw character slice) means the
    overlap never starts mid-word.
    """
    tail = ""
    for sentence in reversed(_split_sentences(text)):
        candidate = f"{sentence} {tail}".strip()
        if len(candidate) > max_chars:
            break
        tail = candidate
    return tail


def _pack_section(sentences: list[str]) -> list[str]:
    """Greedily pack sentences into chunks of ~TARGET_CHUNK_SIZE characters,
    carrying up to CHUNK_OVERLAP characters of trailing sentences forward."""
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + 1 + len(sentence) > TARGET_CHUNK_SIZE:
            chunks.append(current)
            overlap = _tail_overlap(current, CHUNK_OVERLAP)
            current = f"{overlap} {sentence}".strip()
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


def chunk_document(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a document into section-aware chunks.

    1. Split on blank lines into paragraphs.
    2. Treat short, unpunctuated lines as section headers; group the
       paragraphs that follow under that section. Text before the first
       header is labelled "Introduction".
    3. Within each section, split into sentences and pack them into
       ~500-character chunks with sentence-aligned overlap. Chunks never
       cross a section boundary, so every chunk has one clear citation.

    Each chunk dict has: source, title, section, chunk_index, text.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", doc["text"]) if p.strip()]
    if paragraphs and paragraphs[0] == doc["title"]:
        paragraphs = paragraphs[1:]  # the title line is metadata, not content

    sections: list[tuple[str, list[str]]] = [("Introduction", [])]
    for para in paragraphs:
        if _is_section_header(para):
            sections.append((para, []))
        else:
            sections[-1][1].append(para)

    chunks = []
    for section, paras in sections:
        sentences = [s for p in paras for s in _split_sentences(" ".join(p.split()))]
        for text in _pack_section(sentences):
            chunks.append({
                "source": doc["source"],
                "title": doc["title"],
                "section": section,
                "chunk_index": len(chunks),
                "text": text,
            })
    return chunks


# ─── Step 3: Embed text ─────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed `texts` with OpenAI; returns vectors in input order."""
    response = openai.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    ordered = sorted(response.data, key=lambda item: item.index)
    return [item.embedding for item in ordered]


def _embedding_input(chunk: dict[str, Any]) -> str:
    """Text actually sent to the embedder: the chunk prefixed with its story
    title and section, so a chunk that never names its story (e.g. "He bends
    the poker straight again") still lands near questions about that story."""
    return f"{chunk['title']} — {chunk['section']}\n{chunk['text']}"


# ─── Step 4: Set up the Qdrant collection ───────────────────────────────

def setup_collection() -> None:
    """Drop the collection if it exists and create it fresh (cosine, 1536-d).

    Uses delete + create rather than the deprecated `recreate_collection`.
    """
    if qdrant.collection_exists(COLLECTION_NAME):
        qdrant.delete_collection(COLLECTION_NAME)
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
    )


# ─── Step 5: Ingest chunks into Qdrant ──────────────────────────────────

def ingest_chunks(chunks: list[dict[str, Any]]) -> None:
    """Embed every chunk in one batch and upsert into Qdrant.

    Point IDs are deterministic (uuid5 of source + chunk index), so
    re-running ingest overwrites points instead of duplicating them.
    """
    vectors = embed_texts([_embedding_input(c) for c in chunks])
    points = [
        PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"{c['source']}#{c['chunk_index']}")),
            vector=vector,
            payload=c,
        )
        for c, vector in zip(chunks, vectors)
    ]
    qdrant.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
    print(f"  Upserted {len(points)} points into '{COLLECTION_NAME}'")


# ─── Step 6: Retrieve ───────────────────────────────────────────────────

def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Embed `query` and return the top-k chunk payloads, each with its score."""
    [query_vector] = embed_texts([query])
    hits = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=k,
        with_payload=True,
    ).points
    return [{**hit.payload, "score": round(hit.score, 4)} for hit in hits]


# ─── Step 7: Generate the answer ────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant answering questions about a small
collection of Sherlock Holmes stories. You will be given the user's question and
several relevant excerpts. Use ONLY the provided excerpts to answer. If the
excerpts don't contain the answer, say so plainly. Cite the source (story title
+ section) in your answer."""


def _format_context(chunks: list[dict[str, Any]]) -> str:
    """Render retrieved chunks as a context block, each tagged with its source."""
    return "\n\n".join(
        f"[Source: {c['title']} — {c['section']}]\n{c['text']}" for c in chunks
    )


def answer(question: str, k: int = 3) -> dict[str, Any]:
    """Retrieve context for `question`, ask the LLM, and return the result.

    Returns a dict with: question, answer, citations (one per retrieved
    chunk: source, title, section, score) and latency_ms (end to end).
    """
    started = time.perf_counter()
    chunks = retrieve(question, k=k)

    user_message = (
        f"Question: {question}\n\n"
        f"Excerpts:\n{_format_context(chunks)}\n\n"
        "Answer using only these excerpts, citing as [Story title — Section]."
    )
    response = openai.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )

    citations = [
        {key: c[key] for key in ("source", "title", "section", "score")}
        for c in chunks
    ]
    return {
        "question": question,
        "answer": response.choices[0].message.content.strip(),
        "citations": citations,
        "latency_ms": round((time.perf_counter() - started) * 1000),
    }


# ─── Validation harness (provided — do not modify) ──────────────────────

def validate_against(jsonl_path: Path) -> None:
    questions = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    print(f"\n  Validating {len(questions)} questions from {jsonl_path.name}…\n")

    hits = 0
    for q in questions:
        result = answer(q["question"], k=3)
        cited_sources = {cit["source"] for cit in result["citations"]}
        source_hit = q["expected_source"] in cited_sources

        ans_lower = result["answer"].lower()
        facts_hit = sum(1 for fact in q.get("expected_facts", []) if fact.lower() in ans_lower)
        facts_total = len(q.get("expected_facts", []))

        verdict = "✓" if source_hit else "✗"
        print(f"  {verdict} {q['id']}")
        print(f"      Q: {q['question']}")
        print(f"      Cited: {', '.join(cited_sources)}")
        print(f"      Expected: {q['expected_source']}")
        print(f"      Facts matched: {facts_hit}/{facts_total}")
        print(f"      Latency: {result.get('latency_ms', '?')}ms")
        print()
        if source_hit:
            hits += 1

    print(f"  Source-match: {hits}/{len(questions)}")


# ─── CLI (provided — do not modify) ─────────────────────────────────────

def cmd_ingest() -> None:
    print("→ Loading corpus…")
    docs = load_corpus(CORPUS_DIR)
    print(f"  {len(docs)} documents loaded")

    print("→ Chunking…")
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"→ Total chunks: {len(all_chunks)}")
    print("→ Setting up Qdrant collection…")
    setup_collection()

    print("→ Ingesting…")
    ingest_chunks(all_chunks)
    print("\n✓ Done. Try: python mp2_rag.py ask")


def cmd_ask() -> None:
    print("Mini-RAG over the Sherlock Holmes corpus.")
    print("Type your question. Empty line or Ctrl-C to exit.\n")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        result = answer(q, k=3)
        print(f"\n{result['answer']}\n")
        print("  Sources:")
        for c in result["citations"]:
            print(f"    - {c['title']} — {c['section']}")
        print(f"  Latency: {result.get('latency_ms', '?')}ms\n")


def cmd_validate() -> None:
    validate_against(DATA_DIR / "predefined_questions.jsonl")
    learner_path = DATA_DIR / "learner_questions.jsonl"
    if learner_path.exists():
        first = json.loads(learner_path.read_text().splitlines()[0])
        if not first["question"].startswith("Replace this"):
            validate_against(learner_path)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "ingest":   cmd_ingest()
    elif cmd == "ask":    cmd_ask()
    elif cmd == "validate": cmd_validate()
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
