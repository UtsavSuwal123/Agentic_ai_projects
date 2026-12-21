from dotenv import load_dotenv
from pinecone import Pinecone
import os
from google import genai
from google.genai import types
import pymupdf

load_dotenv()

pinecone_client = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
vector_index = pinecone_client.Index("container")

gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def extract_text_from_pdf(pdf_path):
    """
    Extracts text from a PDF file using PyMuPDF (fitz).

    Args:
        pdf_path (str): The path to the PDF file.

    Returns:
        str: The extracted text from the PDF.
    """

    doc = pymupdf.open(pdf_path)
    text = ""

    for page in doc:
        text += page.get_text()

    return text


def embed_text(text):
    """
    Embeds the given text using the Gemini embedding model.

    Args:
        text (str): The text to be embedded.

    Returns:
        list: The embedding vector for the text.
    """

    response = gemini_client.models.embed_content(
        model="gemini-embedding-2",
        contents=text,
        config=types.EmbedContentConfig(output_dimensionality=768)
    )

    vector = response.embeddings[0].values
    return vector

def upsert_vector_to_pinecone(document_texts):
    """
    vectorize and Upserts the given document_texts into the Pinecone vector database.
    """
    upsert_data = []
    for doc_idx, doc_text in enumerate(document_texts):
        vector = embed_text(doc_text)
        record_id = f"doc_{doc_idx}"
        metadata = {"text": doc_text}
        upsert_data.append((record_id, vector, metadata))
    vector_index.upsert(vectors=upsert_data)


if __name__ == "__main__":
    pdf_path = "documents"
    document_files = os.listdir(pdf_path)
    document_texts = []
    for file_name in document_files:
        full_pdf_path = os.path.join(pdf_path, file_name)
        text = extract_text_from_pdf(full_pdf_path)
        document_texts.append(text)
    upsert_vector_to_pinecone(document_texts)
    print("yayyyy successfully vectorized and upserted the documents into Pinecone!")