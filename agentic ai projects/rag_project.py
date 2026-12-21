from dotenv import load_dotenv
import os
import json
from groq import Groq
from create_vectors import embed_text, vector_index

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-20b"


def search_student_docs(query):
    query_vector = embed_text(query)

    similar_docs = vector_index.query(
        vector=query_vector,
        top_k=2,
        include_metadata=True,
    )

    similar_document_text = ""
    for match in similar_docs.matches:
        similar_document_text += match["metadata"]["text"] + "\n"

    # Tool responses must be a non-empty string
    return similar_document_text or "No relevant documents found."


def get_search_tool_properties():
    return {
        "type": "function",
        "function": {
            "name": "search_student_docs",
            "description": "Search student documents to find relevant information to answer the user's question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The question to search for in student documents.",
                    }
                },
                "required": ["query"],
            },
        },
    }


def run_agent_with_tool(user_query):
    system_prompt = {
        "role": "system",
        "content": """
        You are a helpful assistant that answers questions based on student documents.

        If the user asks about a student or their documents, use the search_student_docs tool.
        Answer only from the retrieved information.
        If the information is not in the documents, clearly say that you could not find it.
        Do not invent information.
        """,
    }
    user_prompt = {"role": "user", "content": user_query}

    tools = [get_search_tool_properties()]
    function_to_call = {"search_student_docs": search_student_docs}

    messages = [system_prompt, user_prompt]

    llm_response = groq_client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=tools,
        tool_choice="auto",
    )

    llm_answer = llm_response.choices[0].message
    tool_call_decisions = llm_answer.tool_calls

    if tool_call_decisions:
        messages.append(llm_answer)

        # Run every tool the model asked for
        for tool_call in tool_call_decisions:
            function_name = tool_call.function.name
            function_arguments = json.loads(tool_call.function.arguments)
            print(f"Calling function {function_name} with arguments {function_arguments}")

            function_response = function_to_call[function_name](**function_arguments)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "name": function_name,
                    "content": function_response,
                }
            )

        # Ask the LLM for the final answer once, after all tool results are added
        llm_response = groq_client.chat.completions.create(
            model=MODEL,
            messages=messages,
        )
        result = llm_response.choices[0].message.content
    else:
        result = llm_answer.content

    return result


if __name__ == "__main__":
    while True:
        user_query = input("\nYOU: ")
        if user_query.strip().lower() in ("exit", "quit"):
            break
        print(f"Agent: {run_agent_with_tool(user_query)}")