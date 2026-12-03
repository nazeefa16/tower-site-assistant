# Basic vs advanced retrieval

Knowledge questions: T01, T02, T05, T07, T08, T09, T10 | K = 5 chunks, mapped to sections and deduplicated.

| Relevance set | System | P@K | R@K | MRR | Wrong-model@K (lower is better) |
|---|---|---|---|---|---|
| supplied | basic | 0.257 | 0.762 | 0.857 | 0.290 |
| supplied | advanced | 0.286 | 0.810 | 0.643 | 0.000 |
| extended | basic | 0.314 | 0.652 | 1.000 | 0.290 |
| extended | advanced | 0.343 | 0.688 | 0.786 | 0.000 |

**Result (supplied set):** Recall@K: advanced better (0.762 -> 0.810); MRR: advanced worse (0.857 -> 0.643); Wrong-model@K: advanced better (0.290 -> 0.000).
Advanced retrieval keeps guidance for other equipment models out of the results (lower wrong-model@K), which is the safety-relevant failure in this corpus. Basic semantic search already ranks the expected section highly on these short, clean questions, so ranking metrics leave little room for improvement.

**Basic:** semantic search (Gemini embeddings + FAISS) on the raw question.
**Advanced:** query transformation (when the question has a warning code, add the equipment model from the question or the site register) -> hybrid BM25 (identifier-aware tokenizer) + semantic, fused with RRF -> filter out sections about other models -> FlashRank cross-encoder rerank -> top K.

**Limitations:** the supplied expected sections are a minimum evidence set, not exhaustive relevance judgements; with 1-3 relevant sections and K = 5, Precision@K is capped low for both systems. Additional relevant sections we judged before comparing: T02: TG-04; T05: SOP-06, TG-06; T08: TG-06; T09: TG-02, SOP-01; T10: EM-02. Seven questions is a very small sample; differences of one rank can move the averages noticeably.