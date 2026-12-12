
from sentence_transformers import SentenceTransformer
from src.vector_database import VectorDatabase


class Retriever:

    def __init__(
        self,
        database_path="./vector_db",
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):

        # Load vector database
        self.db = VectorDatabase(database_path)

        # Load the same embedding model used during ingestion
        self.model = SentenceTransformer(model_name)

    def retrieve(self, query, top_k=3):

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        # Step 1: Generate query embedding
        query_embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # Step 2: Search vector database
        results = self.db.similarity_search(
            query_embedding=query_embedding,
            top_k=top_k
        )

        return results

    def retrieve_by_document_type(
    self,
    query,
    document_type,
    top_k=5,
    candidate_k=50):
    # Retrieve a larger candidate set from the database
        results = self.retrieve(query=query, top_k=candidate_k)

        # Keep only the rquested document type
        filtered_results = [
            result for result in results
            if result.get("metadata", {}).get("document_type")
            == document_type
        ]

        return filtered_results[:top_k]
