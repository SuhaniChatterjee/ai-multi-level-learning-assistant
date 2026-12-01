# Retrieval-Augmented Generation

Retrieval-Augmented Generation (RAG) combines an information retrieval system with a generative language model. Instead of relying only on knowledge stored in model weights during training, a RAG system fetches relevant documents at query time and conditions the model on them. This reduces hallucination, allows the system to answer questions about private or recent data, and makes answers auditable because every claim can be traced to a source passage.

## Chunking

Documents are split into chunks before indexing. Chunk size controls a fundamental trade-off: small chunks give precise retrieval but may lack the surrounding context needed to interpret them, while large chunks preserve context but dilute the embedding signal so that the vector represents many topics at once. A typical chunk size is 500 to 1000 characters with 10 to 20 percent overlap. Context-aware chunking improves on fixed-size splitting by respecting sentence, paragraph, and section boundaries, so a chunk never begins or ends mid-thought.

## Embeddings

An embedding model maps text into a dense vector space where semantically similar passages lie close together. Retrieval quality depends heavily on the embedding model. Asymmetric models such as BGE and E5 are trained with different prefixes for queries and passages, and omitting those prefixes measurably degrades accuracy. Embeddings should be normalised so that a dot product equals cosine similarity.

## Hybrid Retrieval

Hybrid retrieval combines dense vector search with sparse keyword search such as BM25. Dense retrieval captures semantic similarity and handles paraphrase well, but it reliably misses rare literal tokens such as error codes, product identifiers, and function names, because those tokens are poorly represented in embedding space. Sparse retrieval matches exact tokens but is blind to synonyms. Reciprocal Rank Fusion merges the two ranked lists using only rank position, which avoids the need to normalise incompatible score scales. A document ranked highly by both retrievers receives the highest fused score, so agreement between retrievers is rewarded.

## Reranking

A cross-encoder reranker scores the query and each candidate document jointly, with full attention between them. This is substantially more accurate than the bi-encoder used for initial retrieval, where query and document are embedded independently and never interact. Cross-encoders are too slow to run over an entire corpus, so the standard two-stage pattern retrieves roughly twenty candidates cheaply and reranks them down to five. Maximal Marginal Relevance can be applied afterwards to reduce redundancy among the selected passages.

## Query Transformation

The user's literal question is often a poor retrieval key. Query rewriting resolves a follow-up such as "why does that happen?" into a standalone question using conversation history. Multi-query retrieval generates several paraphrases and fuses their results. HyDE, or Hypothetical Document Embeddings, generates a plausible answer and embeds that instead of the question, because answers lie closer to passages than questions do in embedding space. Self-query retrieval extracts metadata filters such as a page number or filename from natural language.

## Evaluation

Retrieval is measured with Precision@K, Recall@K, Mean Reciprocal Rank, and Hit Rate. Generation is measured with faithfulness, which asks whether the answer is supported by the retrieved context, and answer relevancy, which asks whether it addresses the question. Groundedness measures the overlap between the answer's content and the supplied sources; a low groundedness score is a strong signal that the model hallucinated.

## Prompt Injection

Retrieved documents are untrusted input. A document may contain adversarial text that impersonates system commands and attempts to hijack the model, overriding its original task. A production RAG system must fence retrieved content in explicit delimiters, state that the content is data rather than instructions, and neutralise instruction-like spans before they reach the prompt. Defending against this matters because the attacker controls the document, not the query.
