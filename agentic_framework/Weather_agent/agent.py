import asyncio
import os

from dotenv import load_dotenv
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types
import requests

load_dotenv()


def get_weather(lat: float, lng: float) -> dict:
    """Fetches current weather and the next 5 hourly forecasts for a latitude/longitude.

    Args:
        lat (float): Latitude of the city.
        lng (float): Longitude of the city.
    """
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lng}"
        "&current_weather=true"
        "&hourly=temperature_2m,apparent_temperature,relative_humidity_2m,windspeed_10m,rain"
    )

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()

        current_weather = data.get("current_weather") or {}
        hourly_data = data.get("hourly") or {}

        if not current_weather:
            return {"error": "weather data is not available for the given coordinates"}

        times = hourly_data.get("time") or []
        hours_count = min(5, len(times))

        next_5_hours = []
        for i in range(hours_count):
            next_5_hours.append(
                {
                    "time": times[i],
                    "temperature_2m": (hourly_data.get("temperature_2m") or [None] * (i + 1))[i],
                    "apparent_temperature": (hourly_data.get("apparent_temperature") or [None] * (i + 1))[i],
                    "relative_humidity_2m": (hourly_data.get("relative_humidity_2m") or [None] * (i + 1))[i],
                    "windspeed_10m": (hourly_data.get("windspeed_10m") or [None] * (i + 1))[i],
                    "rain": (hourly_data.get("rain") or [None] * (i + 1))[i],
                }
            )

        return {
            "current_weather": current_weather,
            "next_5_hours": next_5_hours,
        }

    except Exception as e:
        return {"error": f"something went wrong while fetching weather data: {e}"}


# ADK uses Gemini by default. LiteLlm lets us use other providers.
# format: "<provider>/<model name>"
LLM = LiteLlm(
    model="groq/openai/gpt-oss-20b",
    api_key=os.getenv("GROQ_API_KEY"),
)

# ADK looks for this exact variable name: root_agent
root_agent = Agent(
    name="weather_agent",
    model=LLM,
    description="This agent provides weather information",
    instruction="""You are a helpful assistant that can answer questions about the weather in different cities.
    If the user asks about the weather in a specific city, convert the city to approximate latitude and longitude (or ask if unclear) and call get_weather.
    Anything not related to weather information should be answered based on your own knowledge.""",
    tools=[get_weather],  # just this........ pass the function that's all
)


async def run_agent(prompt: str, user_id: str = "user_1", session_id: str = "session_1") -> str:
    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name="weather_app",
        user_id=user_id,
        session_id=session_id,
    )

    runner = Runner(
        agent=root_agent,
        app_name="weather_app",
        session_service=session_service,
    )

    content = types.Content(
        role="user",
        parts=[types.Part.from_text(text=prompt)],
    )

    final_text = ""
    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=content,
    ):
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(
                part.text for part in event.content.parts if getattr(part, "text", None)
            )

    return final_text


if __name__ == "__main__":
    reply = asyncio.run(run_agent("What is the weather in Bhaktapur right now?"))
    print(reply)