
from pathlib import Path

from src.pdf_loader import extract_text_from_pdf
from src.chunking import split_text_into_chunks
from src.generate_embedding import generate_embeddings
from src.vector_database import VectorDatabase


# ----------------------------------
# 1. Project configuration
# ----------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
DATABASE_PATH = BASE_DIR / "vector_db"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

DOCUMENTS = [
    {
        "path": DATA_DIR / "Navnish_Pandey_cv.pdf",
        "source": "Navnish_Pandey_cv.pdf",
        "document_type": "cv"
    },
    {
        "path": DATA_DIR / "job_description.pdf",
        "source": "job_description.pdf",
        "document_type": "job_description"
    }
]


# ----------------------------------
# 2. Ingest documents
# ----------------------------------

def ingest_documents():

    print("\n" + "=" * 60)
    print("       CV AND JOB DESCRIPTION INGESTION")
    print("=" * 60)

    # Initialize vector database
    db = VectorDatabase(
        database_path=str(DATABASE_PATH)
    )

    total_chunks = 0

    for document in DOCUMENTS:

        pdf_path = document["path"]

        print(f"\nProcessing: {document['source']}")

        # Check whether PDF exists
        if not pdf_path.exists():
            print(f"ERROR: File not found: {pdf_path}")
            continue

        # Extract PDF text
        text = extract_text_from_pdf(str(pdf_path))

        if not text or not text.strip():
            print(f"WARNING: No text extracted from {pdf_path.name}")
            continue

        print(f"Extracted characters: {len(text)}")

        # Split text into chunks
        chunks = split_text_into_chunks(
            text,
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )

        if not chunks:
            print("WARNING: No chunks generated.")
            continue

        print(f"Generated chunks: {len(chunks)}")

        # Generate embeddings
        embeddings = generate_embeddings(chunks)

        # Prepare metadata for every chunk
        metadata = []

        for index, chunk in enumerate(chunks):

            metadata.append({
                "source": document["source"],
                "document_type": document["document_type"],
                "chunk_number": index + 1
            })

        # Store chunks and embeddings
        db.add_documents(
            chunks=chunks,
            embeddings=embeddings,
            metadata=metadata
        )

        total_chunks += len(chunks)

        print(f"Stored {len(chunks)} chunks successfully.")

    # ----------------------------------
    # 3. Display database information
    # ----------------------------------

    print("\n" + "=" * 60)
    print("INGESTION COMPLETED")
    print("=" * 60)

    print(f"Total chunks processed: {total_chunks}")

    print("\nVector Database Information:")

    print(db.get_info())


# ----------------------------------
# 4. Run the Streamlit application
# ----------------------------------

if __name__ == "__main__":
    from frontend.app import run_app

    run_app(ingest_documents=ingest_documents)
