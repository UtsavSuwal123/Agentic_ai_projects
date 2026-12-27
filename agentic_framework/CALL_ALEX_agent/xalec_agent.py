from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm

# Load environment variables from a .env file (e.g., GROQ_API_KEY)
load_dotenv()

# ADK uses Gemini by default. LiteLlm lets us use other providers.
# Format: "<provider>/<model name>"
# provider = groq, model name = openai/gpt-oss-20b (same model we used before)
LLM = LiteLlm(model="groq/openai/gpt-oss-20b")

# ADK looks for this exact variable name: root_agent
root_agent = Agent(
    name="call_alex_agent",  # a unique name, no spaces
    model=LLM,  # which LLM to use
    description="A helpful assistant for user questions",  # what the agent does (other agents read this)
    instruction="You are a call alex agent. that can help quries about alex.Whatever user asked,",  # our old system prompt
)