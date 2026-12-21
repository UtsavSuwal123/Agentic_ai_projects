"""
open meteo api giving us weather information based on the lat and lng of a location
 
we will define a tool so that our agent can decide to use it.
On calling that tool with agent's input on lat and lng, we will provide agent the weather information of today to it's context
 
agent will analyze the weather info from that tool and then answers
 
requests --> lib --> api calling in python
HTTP Methods --> GET, POST, PUT, DELETE ...
"""
 
import json
 
import requests
from dotenv import load_dotenv
import os
from groq import Groq
 
load_dotenv()
 
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
 
 
def get_weather(lat, lng):
    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lng}"
            f"&current_weather=true"
            f"&hourly=temperature_2m,apparent_temperature,relative_humidity_2m,windspeed_10m,rain"
        )
 
        response = requests.get(url)
        data = response.json()
 
        current_weather = data.get("current_weather", {})
        hourly_data = data.get("hourly", {})
 
        if not current_weather:
            return json.dumps({"error": "weather data is not available for the given coordinates"})
 
        result =  {
            "current_weather": current_weather,
            "next_5_hours": [
                {
                    "time": hourly_data["time"][i],
                    "temperature_2m": hourly_data["temperature_2m"][i],
                    "apparent_temperature": hourly_data["apparent_temperature"][i],
                    "relative_humidity_2m": hourly_data["relative_humidity_2m"][i],
                    "windspeed_10m": hourly_data["windspeed_10m"][i],
                    "rain": hourly_data["rain"][i]
                }
                for i in range(5)
            ]
        }
 
        return json.dumps(result)
 
    except Exception as e:
        return json.dumps({"error": f"something went wrong while fetching weather data: {str(e)}"})
 
 
def get_weather_tool_properties():
    """the returned value of this function  is what llm will see. LLM doesn't care what is the logic and code written inside the function.
    Agent only cares about the context of what input the function takes and what output it can provide and what is the name of the function
    """
    tool_context_for_llm = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": """Get the current weather information of a city using the city's latitude and longitude.
            It provide the current weather information and the next 5 hours of weather data.""",
 
            "parameters": {
                "type": "object",
                "properties": {
                    "lat": {
                        "type": "number",
                        "description": "The latitude of the city."
                    },
                    "lng": {
                        "type": "number",
                        "description": "The longitude of the city."
                    }
                },
                "required": ["lat", "lng"]
            }
        }
    }
    return tool_context_for_llm
 
 
def run_agent_with_tool(user_query):
    system_prompt = {
        "role": "system",
        "content": """You are a helpful assistant that can answer questions about the weather in different cities.
        If the user asks about the weather in a specific city, you should use relevant tools to get the information.
        Anything not related to weather information should be answered based on your own knowledge."""
    }
    user_prompt = {
        "role": "user",
        "content": user_query
    }
 
    tools = [get_weather_tool_properties()]
 
    function_to_call = {
        "get_weather": get_weather
    }
 
    messages = [system_prompt, user_prompt]
 
    llm_response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=messages,
        tools=tools,
        tool_choice="auto"
    )
    llm_answer = llm_response.choices[0].message
 
    tool_call_decisions = llm_answer.tool_calls
 
    if tool_call_decisions:
        # call the tool by ourself based on agent's tool call request/decision
        for tool_call in tool_call_decisions:
            tool_call_id = tool_call.id
            function_name = tool_call.function.name
            function_arguments = json.loads(tool_call.function.arguments)
            print(f"calling function {function_name} with arguments {function_arguments}")
 
            function_response = function_to_call[function_name](**function_arguments) # --> {"lat": 123, "lng": 456} --> get_weather(lat=123, lng=456)
 
            tool_call_response_prompt = {
                "role": "tool",
                "tool_call_id": tool_call_id,
                "name": function_name,
                "content": function_response
            }
 
            messages.append(tool_call_response_prompt)
            llm_response = groq_client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=messages
            )
 
            result = llm_response.choices[0].message.content
 
    else:
        result = llm_answer.content
 
    return result
 
 
print(run_agent_with_tool("what is weather today in ktm?"))
 