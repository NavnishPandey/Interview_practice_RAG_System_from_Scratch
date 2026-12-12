# pdf_loader.py

import fitz


def extract_text_from_pdf(pdf_path):
    extracted_text = ""

    try:
        pdf_document = fitz.open(pdf_path)

        for page_number, page in enumerate(pdf_document):
            page_text = page.get_text("text")
            extracted_text += f"\n{page_text}"

            print(f"Processed page {page_number + 1}")

        pdf_document.close()

    except Exception as error:
        raise RuntimeError(f"Error reading PDF: {error}")

    if not extracted_text.strip():
        raise ValueError(
            f"No text extracted from {pdf_path}. "
            "The PDF may be scanned and require OCR."
        )

    return extracted_text