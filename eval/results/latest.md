# FinAssist evaluation

> Local smoke run with a small, author-created evaluation set, mock LLM, hash embeddings, and an in-memory Qdrant-compatible test double. Token-cost and latency figures are not real-provider or real-Qdrant benchmarks; rerun with the official dependencies before reporting performance.

Config: LLM=`mock` (rule-based mock), embeddings=`hash`, relevance threshold=0.24, k=4

| Area | Metric | Value |
|---|---|---|
| Retrieval | hit@1 / hit@3 / MRR (n=22) | 100.0% / 100.0% / 1.000 |
| Retrieval | false-accept rate on out-of-KB questions (n=8) | 0.0% |
| Answers | correctness (all required facts present) | 81.8% |
| Answers | correct refusal rate on unsupported questions | 100.0% |
| Answers | hallucination rate (bad/missing citation, answered unsupported Q) | 0.0% |
| Tools | execution success incl. confirmation gate (n=9) | 100.0% |
| Performance | latency p50 / p95 | 0.004s / 0.008s |
| Performance | cost per query | $0.00076 |
| ML | categoriser accuracy on *unseen* merchants | 45.9% |
