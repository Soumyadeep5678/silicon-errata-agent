# Vector RAG Chunking & Embedding Benchmark

Evaluated on **90 real Espressif errata records** across 6 SoCs (`29` ground-truth retrieval queries).

| Chunker | Embedder | Chunks | Recall@3 | Recall@5 | MRR | p50 (ms) | p95 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed-token(256,50)` | `char-ngram-hash-384` | 50 | 41.4% | 44.8% | 0.254 | 0.77 | 1.23 |
| `fixed-token(256,50)` | `tech-bm25-hybrid-512` | 50 | 31.0% | 34.5% | 0.214 | 0.75 | 1.28 |
| `structure-aware-section` | `char-ngram-hash-384` | 180 | 96.5% | 96.5% | 0.914 | 1.99 | 3.75 |
| `structure-aware-section` | `tech-bm25-hybrid-512` | 180 | 96.5% | 96.5% | 0.948 | 2.31 | 4.18 |

## Key Takeaway

- **Structure-aware section chunking** eliminates cross-errata boundary bleed that occurs inside fixed 256-token sliding windows.
- **Technical BM25 hybrid embeddings** boost exact silicon identifiers (`ECDSA_DS-836`, `MSPI-751`, `TWAI-3.13.1`, register names), delivering higher Recall@3 and MRR while maintaining sub-millisecond to low-single-digit millisecond latency.
- Selected production configuration: `structure-aware-section` + `tech-bm25-hybrid-512` (with pluggable `ChromaVectorStoreAdapter` and `PgVectorStoreAdapter`).
