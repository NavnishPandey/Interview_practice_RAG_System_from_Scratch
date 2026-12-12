from sentence_transformers import SentenceTransformer
import numpy as np


def generate_embeddings(
    chunks,
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    batch_size=32
):
    """
    Generate embeddings for a list of text chunks.

    Args:
        chunks: List of text chunks.
        model_name: Pretrained embedding model.
        batch_size: Number of chunks processed at once.

    Returns:
        NumPy array containing embeddings.
    """

    if not chunks:
        raise ValueError("Chunks list cannot be empty.")

    if not all(isinstance(chunk, str) and chunk.strip() for chunk in chunks):
        raise ValueError("Every chunk must be a non-empty string.")

    if batch_size <= 0:
        raise ValueError("Batch size must be greater than zero.")

    # Load embedding model
    print("Loading embedding model...")

    model = SentenceTransformer(model_name)

    # Convert text chunks into embeddings
    print("Generating embeddings...")

    embeddings = model.encode(
        chunks,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    print("Embedding generation completed!")

    return embeddings


