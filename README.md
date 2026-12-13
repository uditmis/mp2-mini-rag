# MP2 · Mini-RAG — Ask Your Documents

A from-scratch retrieval-augmented generation pipeline over five Sherlock Holmes
story summaries. It uses `openai` (`text-embedding-3-small`, `gpt-4o-mini`) and
`qdrant-client` directly, with no LangChain or LlamaIndex.

```
corpus/*.txt → section-aware chunks → embeddings → Qdrant
question → embed → top-3 chunks → gpt-4o-mini → answer + [Story — Section] citations
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # fill in OPENAI_API_KEY (+ OPENAI_BASE_URL for Vocareum);
                            # QDRANT_URL optional — unset uses local embedded Qdrant
source .env                 # (python-dotenv also loads .env automatically)
```

## Run

```bash
python mp2_rag.py ingest     # load → chunk (80 chunks) → embed → upsert
python mp2_rag.py ask        # interactive Q&A with sources
python mp2_rag.py validate   # 2 predefined + 3 learner questions, source-match check
```

## Design choices

| Stage | Choice |
|---|---|
| Chunking | Split on blank lines; short unpunctuated lines become section headers; sentences packed to ~500 chars with ~80 chars of whole-sentence overlap; chunks never cross a section, so each has one citation |
| Embedding input | `"<Story title> — <Section>\n<chunk text>"`, so chunks that never name their story still carry it |
| Vector store | Qdrant, cosine, 1536-d; deterministic uuid5 point IDs so re-ingest overwrites |
| Retrieval | Dense top-k = 3 via `query_points` |
| Generation | `gpt-4o-mini`, temperature 0, excerpts tagged `[Source: title — section]`, "use ONLY the excerpts" prompt |

## Files

| File | Purpose |
|---|---|
| `mp2_rag.py` | The pipeline |
| `data/predefined_questions.jsonl` | 2 provided questions |
| `data/learner_questions.jsonl` | 3 learner-authored questions |
| `mp2_reflection.md` | Reflection |
| `mp2_validation.txt` | Output of `python mp2_rag.py validate` |
| `corpus/` | Story summaries (public-domain plots, course-written summaries) |
