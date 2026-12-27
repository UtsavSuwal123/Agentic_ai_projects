import streamlit as st
import os

from groq import Groq
from dotenv import load_dotenv

from rag import retrieve_context

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


st.set_page_config(
    page_title="RAG AI Assistant",
    page_icon="🤖",
    layout="centered"
)


st.title("🤖 RAG Conversational AI")
st.caption("Powered by Groq, Pinecone and Gemini Embeddings")


# Session Memory

if "messages" not in st.session_state:
    st.session_state.messages = []


# Sidebar

with st.sidebar:

    st.title("Settings")

    st.write("Conversational AI Agent")

    if st.button("Clear Chat", use_container_width=True):

        st.session_state.messages = []

        st.rerun()

    st.divider()

    st.write("Memory: Active")
    st.write("RAG: Enabled")
    st.write("Model: Groq")


# Display Previous Messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# User Input

user_input = st.chat_input(
    "Ask something..."
)


if user_input:

    # Display User Message

    with st.chat_message("user"):

        st.markdown(user_input)

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })


    # Retrieve Relevant Information

    with st.spinner("Searching knowledge base..."):

        try:

            context = retrieve_context(user_input)

        except Exception as e:

            st.error(f"RAG Error: {e}")
            st.stop()


    # System Prompt

    system_prompt = f"""
You are a helpful conversational AI assistant.

Answer the user's questions using the retrieved
knowledge base whenever relevant.

Rules:

1. Use the retrieved context to answer factual questions.
2. Do not invent information that is not available.
3. If the answer is not in the knowledge base,
   clearly say that you could not find the information.
4. Maintain conversation context.
5. Give clear and understandable answers.

Retrieved Knowledge:

{context}
"""


    # Prepare Conversation History

    messages = [
        {
            "role": "system",
            "content": system_prompt
        }
    ]

    messages.extend(
        st.session_state.messages[-11:]
    )


    # Generate AI Response

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                response = client.chat.completions.create(
                    model=os.getenv(
                        "GROQ_MODEL",
                        "llama-3.3-70b-versatile"
                    ),

                    messages=messages,

                    temperature=0.5,

                    max_tokens=1024
                )

                assistant_response = (
                    response.choices[0].message.content
                )

                st.markdown(assistant_response)

                # Save Assistant Message

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": assistant_response
                })

            except Exception as e:

                st.error(f"Groq Error: {e}")