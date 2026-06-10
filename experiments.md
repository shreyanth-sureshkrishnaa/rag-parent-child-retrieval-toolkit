# Retrieval Experiments

## Setup

All experiments use the same 4-document corpus (AttentionIsAllYouNeed, BERT, RAG, ColBERT papers)
evaluated against a 12-question golden set with source + keyword matching.

---

## Results Summary

| Experiment | Child Size | Hit Rate | MRR   | Avg Score |
|------------|-----------|----------|-------|-----------|
| Baseline   | 128       | 91.67%   | 0.757 | 0.609     |
| Exp 1      | 64        | 83.33%   | 0.674 | 0.649     |
| Exp 2      | 256       | 100.00%  | 0.778 | 0.575     |

**Winner: Experiment 2** — child size 256 achieves perfect hit rate and highest MRR.

---

## Baseline

- **Model:** all-MiniLM-L6-v2
- **Chunk size:** 512 (parent) / 128 (child)
- **Overlap:** 64 (parent) / 16 (child)
- **Top-k:** 5

| Metric     | Score  |
|------------|--------|
| Hit Rate   | 91.67% |
| MRR        | 0.757  |
| Avg Score  | 0.609  |

---

## Experiment 1 — Smaller child chunks

- **Model:** all-MiniLM-L6-v2
- **Chunk size:** 512 (parent) / 64 (child)
- **Overlap:** 64 (parent) / 16 (child)
- **Top-k:** 5

| Metric     | Score  |
|------------|--------|
| Hit Rate   | 83.33% |
| MRR        | 0.674  |
| Avg Score  | 0.649  |

**Finding:** Smaller child chunks hurt both hit rate and MRR. At 64 words, chunks are too
narrow — the embedding averages over too little context to match query semantics reliably.
Higher avg similarity score suggests confident but wrong retrievals.

---

## Experiment 2 — Larger child chunks

- **Model:** all-MiniLM-L6-v2
- **Chunk size:** 512 (parent) / 256 (child)
- **Overlap:** 64 (parent) / 16 (child)
- **Top-k:** 5

| Metric     | Score  |
|------------|--------|
| Hit Rate   | 100.00%|
| MRR        | 0.778  |
| Avg Score  | 0.575  |

**Finding:** Larger child chunks achieve perfect hit rate. More context per chunk produces
richer embeddings that match query intent better. Lower avg similarity reflects the model
distributing attention across more words, but ranking quality improves overall.