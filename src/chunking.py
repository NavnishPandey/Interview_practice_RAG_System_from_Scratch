
def split_text_into_chunks(
    text,
    chunk_size=1000,
    chunk_overlap=200
):
    """
    Split text into smaller chunks.

    Args:
        text: Input document text.
        chunk_size: Maximum characters per chunk (default 1000).
        chunk_overlap: Number of overlapping characters (default 200).

    Returns:
        List of text chunks.
    """

    # Validate inputs
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than 0.")

    if chunk_overlap < 0:
        raise ValueError("Chunk overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:

        # Calculate end position
        end = start + chunk_size

        # Extract chunk
        chunk = text[start:end]

        # Remove unnecessary whitespace
        chunk = chunk.strip()

        if chunk:
            chunks.append(chunk)

        # Move forward while maintaining overlap
        start += chunk_size - chunk_overlap

    return chunks