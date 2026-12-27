import asyncio
 
from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.sessions import InMemorySessionService
from google.adk.runners import Runner
from google.genai import types
 
 
 
load_dotenv()
 
# ADK uses Gemini by default. LiteLlm lets us use other providers.
# format: "<provider>/<model name>"
# provider = groq, model name = openai/gpt-oss-20b (same model we used before)
LLM = LiteLlm(model="groq/openai/gpt-oss-20b")
 
# ADK looks for this exact variable name: root_agent
root_agent = Agent(
    name="poem_agent",                       # a unique name, no spaces
    model=LLM,                               # which LLM to use
    description="This agent writes poems",   # what the agent does (other agents read this)
    instruction="You are a helpful assistant. Answer every question with a short poem.",  # our old system prompt
)
 
 
async def ask(runner, user_id, session_id, query):
    message = types.Content(role="user", parts=[types.Part(text=query)])
 
    final_answer = ""
 
    async for event in runner.run_async(user_id=user_id, session_id=session_id, new_message=message):
        parts = event.content.parts if event.content and event.content.parts else []
        for part in parts:
            if part.function_call:
                print(f"Agent is calling tool: {part.function_call.name} with arguments {part.function_call.args}")
            elif part.function_response:
                print("Tool call response received")
            elif part.text and part.thought:
                print(f"Agent is thinking: {part.text}")
            # elif part.text:
            #     print(f"Something Agent sent: {part.text}")
 
        if event.is_final_response():
            final_answer = "".join(p.text for p in parts if p.text and not p.thought)
 
    return final_answer
 
 
async def main(user_query):
    APP_NAME = "poem_agent"
    USER_ID = "gagan_123"
    SESSION_ID = "123456"
 
 
    session_service = InMemorySessionService()
 
    await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID)
 
 
    # The Runner connects everything: which agent to run and where the history is.
    runner = Runner(
        agent=root_agent,
        app_name=APP_NAME,   # must be the same app_name used in create_session
        session_service=session_service,
    )
 
    result = await ask(runner, USER_ID, SESSION_ID, user_query)
    return result
 
 
print(asyncio.run(main("Write a poem for the title Gagan")))
 
 