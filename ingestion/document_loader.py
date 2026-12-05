import fitz
from pathlib import Path

from document_identity import document_id_for, sha256_file


def load_pdf(file_path):

    documents = []
    file_path = Path(file_path)
    file_hash = sha256_file(file_path)
    file_name = file_path.name
    document_id = document_id_for(file_hash, file_name)

    pdf = fitz.open(file_path)

    for page_number, page in enumerate(pdf):

        text = page.get_text("text")

        if text.strip():

            documents.append({
                "text": text,
                "metadata": {
                    "source": file_name,
                    "file_name": file_name,
                    "file_hash": file_hash,
                    "document_id": document_id,
                    "page": page_number + 1,
                }
            })

    pdf.close()

    return documents


def load_documents(folder_path):

    all_documents = []

    for file_path in Path(folder_path).glob("*.pdf"):

        documents = load_pdf(file_path)

        all_documents.extend(documents)

    return all_documents