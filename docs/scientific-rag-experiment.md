# Scientific RAG experiment

This report describes the validated Kaggle implementation supplied in the final source archive. The release branch is being updated separately; these results do not describe the older implementation on main.

## Training

Gemma 2 2B Instruct, NF4 double quantization, FP16 compute, LoRA rank 16, alpha 32, dropout 0.05. QASPER: 2,000 training, 200 validation and 200 test examples, with disjoint paper IDs. Assistant-only loss, two epochs, 500 optimizer steps. Training completed in 87.3 minutes on a Tesla T4.

## Results

| Evaluation | Base token F1 | Fine-tuned token F1 | Base EM | Fine-tuned EM |
|---|---:|---:|---:|---:|
| Supplied evidence, 200 test questions | 35.79% | 57.54% | 3% | 33.5% |
| Retrieved evidence, 200 test questions | 47.90% | 42.90% | 18.5% | 24.5% |

The supplied-evidence F1 improvement is 60.76% relative, not end-to-end RAG accuracy. The same test questions were reused for the final retrieval experiment.

## Retrieval and serving

MiniLM embeddings, FAISS and BM25, reciprocal rank fusion (constant 60), 30 candidates, cross-encoder reranking, top 10, 896-token prompt budget and 128 generated tokens. The paper-scoped benchmark indexed 159 papers and 11,273 chunks. Recall@10 was 75.51%, Hit@10 84.49%, and mean base RAG latency 1.82 seconds. Base mode is the preferred default; the adapter is experimental.

The final Kaggle source passed 30 regression tests. A controlled two-page PDF smoke test yielded 5/5 correct base responses and 2/5 fine-tuned responses. Dynamic PDF upload and two new-knowledge queries passed.

## Limitations

NLI is advisory, not a guarantee of grounding. Fine-tuned mode exhibited excessive abstention and an ungrounded answer. Returned source passages are context, not necessarily verified citations. The benchmark is paper-scoped rather than corpus-wide. GPU memory measurements exclude auxiliary GPU usage. Production concurrency and cold API model loading were not independently validated. Adapter weights and private data are not bundled.

## Attribution

The implementation extends chulparyuvraj/rag-document-qa under its original MIT license. Gemma weights are governed by their own terms.
