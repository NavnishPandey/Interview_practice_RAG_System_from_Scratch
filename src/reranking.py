
import numpy as np
from sentence_transformers import CrossEncoder


class Reranker:

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L6-v2",
        batch_size=16
    ):

        print("Loading Cross-Encoder reranker...")

        self.model = CrossEncoder(model_name)

        self.batch_size = batch_size

        print("Reranker loaded successfully!")

    # ---------------------------------
    # Rerank retrieved documents
    # ---------------------------------

    def rerank(self, query, retrieved_chunks, top_k=3):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if not retrieved_chunks:
            return []

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        # Create query-document pairs
        pairs = [
            (query, chunk["text"])
            for chunk in retrieved_chunks
        ]

        # Generate Cross-Encoder scores
        scores = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False
        )

        scores = np.asarray(scores).reshape(-1)

        if len(scores) != len(retrieved_chunks):
            raise ValueError("Reranker returned an unexpected number of scores.")

        if not np.isfinite(scores).all():
            raise ValueError("Reranker returned invalid scores.")

        # Attach reranking scores to chunks
        reranked_results = []

        for chunk, score in zip(retrieved_chunks, scores):

            result = chunk.copy()

            # Preserve original vector similarity score
            result["vector_score"] = result.get("score")

            # Add Cross-Encoder score
            result["rerank_score"] = float(score)

            reranked_results.append(result)

        # Sort by reranking score
        reranked_results.sort(
            key=lambda x: x["rerank_score"],
            reverse=True
        )

        # Return final Top-K results
        return reranked_results[:top_k]


