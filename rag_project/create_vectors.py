
from dotenv import load_dotenv
from pinecone import Pinecone
from google import genai
from google.genai import types
import os
import pymupdf

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not PINECONE_API_KEY or not GEMINI_API_KEY:
    raise ValueError("Missing Pinecone or Gemini API key in .env")

pinecone_client = Pinecone(api_key=PINECONE_API_KEY)
vector_index = pinecone_client.Index("container")

gemini_client = genai.Client(api_key=GEMINI_API_KEY)


def extract_text_from_pdf(pdf_path):
    doc = pymupdf.open(pdf_path)

    text = ""

    for page in doc:
        text += page.get_text() + "\n"

    doc.close()

    return text.strip()


def embed_text(text):

    response = gemini_client.models.embed_content(
        model="gemini-embedding-2",
        contents=text,
        config=types.EmbedContentConfig(
            output_dimensionality=768,
            task_type="RETRIEVAL_DOCUMENT"
        )
    )

    return response.embeddings[0].values


def upsert_vector_to_pinecone(document_texts):

    upsert_data = []

    for doc_idx, doc_text in enumerate(document_texts):

        if not doc_text.strip():
            continue

        vector = embed_text(doc_text)

        if len(vector) != 768:
            raise ValueError(
                f"Incorrect embedding dimension: {len(vector)}"
            )

        upsert_data.append({
            "id": f"doc_{doc_idx}",
            "values": vector,
            "metadata": {
                "text": doc_text,
                "document_id": str(doc_idx)
            }
        })

    if not upsert_data:
        raise ValueError("No valid PDF text found.")

    vector_index.upsert(vectors=upsert_data)

    print("Successfully uploaded documents to Pinecone!")


if __name__ == "__main__":

    pdf_path = os.path.join(
        os.path.dirname(__file__),
        "documents"
    )

    if not os.path.isdir(pdf_path):
        raise FileNotFoundError(
            f"Documents folder not found: {pdf_path}"
        )

    document_files = [
        file for file in os.listdir(pdf_path)
        if file.lower().endswith(".pdf")
    ]

    if not document_files:
        raise ValueError("No PDF files found in documents folder.")

    document_texts = []

    for file_name in document_files:

        full_pdf_path = os.path.join(pdf_path, file_name)

        print(f"Reading: {file_name}")

        text = extract_text_from_pdf(full_pdf_path)

        if text:
            document_texts.append(text)
        else:
            print(f"Skipping empty PDF: {file_name}")

    upsert_vector_to_pinecone(document_texts)

    print("All documents vectorized successfully!")
