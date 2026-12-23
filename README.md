# Contract evidence search

Find the clause supporting an answer in three fictional agreements. Every quote maps to the source file, section and exact line span. Try **What monthly uptime is guaranteed?** to locate the 99.9% commitment and its scheduled maintenance exception.

```bash
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
python -m pytest -q
python evaluate.py
```

## Retrieval path

```mermaid
flowchart LR
  T[Local agreements] --> S[Clause or paragraph spans]
  S --> B[BM25]
  S --> V[Character trigram vectors]
  B --> R[Combine and rerank top 12]
  V --> R
  R --> G{Term coverage}
  G -->|Low| A[Abstain]
  G -->|Supported| C[Verbatim evidence and line references]
```

Run `python ingestion.py` to inspect a reproducible JSONL index. The Streamlit app builds the small index in memory. Restart after changing the corpus. The splitter preserves the first sentence under each heading. Local search uses BM25, cosine similarity on character trigrams, and reranking based on coverage within individual lines. For semantic vectors, pass an encoder implementing the SentenceTransformers encode interface to `Retriever(encoder=...)` in Python.

Set GOOGLE_API_KEY and explicitly enable the shorter quotation option to send a question and its top passage to Gemini. The output must occur verbatim in that passage. The local path needs no credentials.

## What the evaluation shows

[View the measured comparison](evaluation.md) across [16 labelled questions and five unanswerable questions](questions.json). A hit requires the correct agreement, section and evidence substring. Hybrid clause search found 16/16 at rank one, versus 14/16 with BM25. Paragraph BM25 also reached 16/16. On this small set it is a simpler alternative. Median latency measures local retrieval only. Each local mode used zero paid tokens. No generation cost or neural model performance is inferred.

These fixtures exercise regression cases, not generalisation to new contracts. A coverage threshold can miss paraphrases or retrieve a relevant topic without an answer. The tool displays the actual clause for review. Search is designed for a small trusted corpus with simple numbered headings.

## Container

```bash
docker build -t clauses .
docker run --rm -p 127.0.0.1:8501:8501 clauses
```
