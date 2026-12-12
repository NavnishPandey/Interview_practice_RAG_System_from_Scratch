
import os
import json
import numpy as np
import uuid


class VectorDatabase:

    def __init__(self, database_path="./vector_db"):

        self.database_path = database_path

        os.makedirs(self.database_path, exist_ok=True)

        self.vectors_file = os.path.join(
            database_path, "vectors.npy"
        )

        self.documents_file = os.path.join(
            database_path, "documents.json"
        )

        self.metadata_file = os.path.join(
            database_path, "metadata.json"
        )

        # Load existing database
        self.vectors = self.load_vectors()
        self.documents = self.load_json(self.documents_file)
        self.metadata = self.load_json(self.metadata_file)

    # ---------------------------------
    # Load existing vectors
    # ---------------------------------

    def load_vectors(self):

        if os.path.exists(self.vectors_file):
            return np.load(self.vectors_file)

        return np.empty((0, 0), dtype=np.float32)

    # ---------------------------------
    # Load JSON files
    # ---------------------------------

    def load_json(self, file_path):

        if os.path.exists(file_path):

            with open(file_path, "r", encoding="utf-8") as file:
                return json.load(file)

        return []

    # ---------------------------------
    # Add vectors to database
    # ---------------------------------

    def add_documents(self, chunks, embeddings, metadata=None):

        embeddings = np.asarray(embeddings, dtype=np.float32)

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks and embeddings must match."
            )

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array.")

        if not np.isfinite(embeddings).all():
            raise ValueError("Embeddings contain invalid values.")

        if len(embeddings) == 0:
            return

        if self.vectors.shape[0] > 0:

            if embeddings.shape[1] != self.vectors.shape[1]:
                raise ValueError("Embedding dimensions do not match.")

            self.vectors = np.vstack(
                [self.vectors, embeddings]
            )

        else:
            self.vectors = embeddings

        # Store documents and metadata
        for i, chunk in enumerate(chunks):

            document_id = str(uuid.uuid4())

            self.documents.append({
                "id": document_id,
                "text": chunk
            })

            chunk_metadata = metadata[i] if metadata else {}

            self.metadata.append({
                "id": document_id,
                **chunk_metadata
            })

        # Save everything locally
        self.save_database()

        print("Documents added successfully!")

    # ---------------------------------
    # Save database
    # ---------------------------------

    def save_database(self):

        np.save(self.vectors_file, self.vectors)

        with open(
            self.documents_file, "w", encoding="utf-8"
        ) as file:

            json.dump(
                self.documents, file, indent=4, ensure_ascii=False
            )

        with open(
            self.metadata_file, "w", encoding="utf-8"
        ) as file:

            json.dump(
                self.metadata, file, indent=4, ensure_ascii=False
            )

        print("Vector database saved successfully!")

    # ---------------------------------
    # Get database information
    # ---------------------------------

    def get_info(self):

        return {
            "total_documents": len(self.documents),
            "embedding_dimensions": (
                self.vectors.shape[1]
                if self.vectors.ndim == 2 and self.vectors.shape[0] > 0
                else 0
            ),
            "storage_path": self.database_path
        }

    
    # ---------------------------------
    # Similarity Search
    # ---------------------------------

    def similarity_search(self, query_embedding, top_k=3):

        if len(self.documents) == 0:
            return []

        query_embedding = np.asarray(
            query_embedding, dtype=np.float32
        ).reshape(-1)

        if not np.isfinite(query_embedding).all():
            raise ValueError("Query embedding contains invalid values.")

        if self.vectors.shape[1] != len(query_embedding):
            raise ValueError("Query and database dimensions do not match.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if len(self.documents) != len(self.vectors):
            raise ValueError("Documents and vectors are not aligned.")

        # Normalize query vector
        norm = np.linalg.norm(query_embedding)

        if norm == 0:
            raise ValueError("Query embedding cannot be a zero vector.")

        query_embedding = query_embedding / norm

        # Calculate cosine similarity
        similarity_scores = np.dot(
            self.vectors, query_embedding
        )

        # Get indices of top matching chunks
        top_indices = np.argsort(
            similarity_scores
        )[::-1][:top_k]

        results = []

        for index in top_indices:

            results.append({
                "id": self.documents[index]["id"],
                "text": self.documents[index]["text"],
                "metadata": self.metadata[index],
                "score": float(similarity_scores[index])
            })

        return results

