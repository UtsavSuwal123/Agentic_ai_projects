
import os
from dotenv import load_dotenv
from pinecone import Pinecone, EmbedQuery
load_dotenv()
pinecone_client = Pinecone(
    api_key=os.getenv("PINECONE_API_KEY")
)

index = pinecone_client.Index(
    os.getenv("PINECONE_INDEX_NAME")
)



def retrieve_context(query):

    results = index.documents.search(
        namespace=os.getenv("PINECONE_NAMESPACE"),
        top_k=5,
        score_by=[
            EmbedQuery(
                field="chunk_text",
                query=query
            )
        ],
        include_fields=["chunk_text"]
    )

    documents = []

    print("\n========== RAG DEBUG ==========")
    print("User Query:", query)
    print("Documents Retrieved:", len(results.matches))

    for i, match in enumerate(results.matches):

        content = match.get("chunk_text")

        print(f"\nDocument {i + 1}")
        print("Score:", match.score)
        print("Content:", content)

        if content:
            documents.append(content)

    print("\n========== END DEBUG ==========\n")

    return "\n\n".join(documents)

