import datetime
from typing import Any, cast

import openai
import orjson
import requests
from bs4 import BeautifulSoup
from termcolor import cprint

# model = "ai21labs/AI21-Jamba-Reasoning-3B"
# model = "ibm-granite/granite-4.0-h-micro"
model = "ibm-granite/granite-4.0-h-tiny"

client = openai.OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="",
)

prompt = "Research throughly and esitmate the exactly total price of holiday trip from Amsterdam to Paris this week. Citation source and plan out for me the whole trip for 4 days. Provide solid calculation. I want to have very fun holiday weekend"  # noqa: E501

messages = [
    {
        "role": "system",
        "content": "You are a research agent. Research and give final report to the user",  # noqa: 501
    }
]

tools = [
    {
        "type": "function",
        "function": {
            "name": "search_web",
            "description": "Search the web for information",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_link_content",
            "description": "Get the content of a link",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The URL of the link",
                        "format": "uri",
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "Get the current time",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Calculate a mathematical expression",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The mathematical expression to calculate. Example could be '2+2' or '2^2', Everything must use markdown mathematic.",  # noqa: E501
                        "format": "string",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]


def get_current_time() -> str:
    """Get the current time"""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def calculate(expression: str) -> str:
    """Calculate a mathematical expression."""
    try:
        # Clean up the expression
        expression = expression.strip()

        # Replace common markdown math symbols with Python operators
        expression = expression.replace("^", "**")
        expression = expression.replace("×", "*")
        expression = expression.replace("÷", "/")
        expression = expression.replace("−", "-")  # Unicode minus

        # Handle spaces around operators for better parsing
        expression = expression.replace(" ", "")

        # Use eval with restricted globals for safety
        allowed_names = {
            "abs": abs,
            "round": round,
            "min": min,
            "max": max,
            "sum": sum,
            "pow": pow,
            "float": float,
            "int": int,
        }
        result = eval(expression, {"__builtins__": {}}, allowed_names)

        # Format result: if it's a float with no decimal part, show as int
        if isinstance(result, float) and result.is_integer():
            return str(int(result))
        return str(result)
    except Exception as e:
        return f"Error calculating: {str(e)}"


def search_web(query: str) -> str:
    """Search the web using Google Custom Search API."""
    api_key = "AIzaSyArWa5QXObVTCH0TwgK2tiwENPuRZaUTlU"
    search_engine_id = "e73cbf4ef32954868"

    url = "https://www.googleapis.com/customsearch/v1"
    params = {"key": api_key, "cx": search_engine_id, "q": query}

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        if "items" not in data:
            return "No search results found."

        # Format results
        results = []
        for item in data["items"][:5]:  # Return top 5 results
            results.append(
                f"Title: {item['title']}\n"
                f"URL: {item['link']}\n"
                f"Snippet: {item['snippet']}\n"
            )

        return "\n".join(results)
    except Exception as e:
        return f"Error searching: {str(e)}"


def get_current_link_content(url: str) -> str:
    """Get the text content of a webpage."""
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        # Parse HTML and extract clean text
        soup = BeautifulSoup(response.text, "html.parser")

        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()

        # Get text and clean up whitespace
        text = soup.get_text()
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))  # noqa: E501
        text = "\n".join(chunk for chunk in chunks if chunk)

        return text
    except Exception as e:
        return f"Error fetching content: {str(e)}"


while True:
    # Get user input
    cprint("[USER]", "yellow")
    prompt = input("")

    if prompt == "/exit":
        break

    # Add user message into the messages list
    messages.append({"role": "user", "content": prompt})

    while True:
        cprint("\n[ASSISTANT]", "light_magenta")
        stream = client.chat.completions.create(
            model=model,
            messages=cast(Any, messages),
            stream=True,
            max_tokens=4096,
            tools=cast(Any, tools),
            tool_choice="auto",
        )

        # Stream the response token by token
        response = []
        reasoning = []
        tool = {}
        for chunk in stream:
            delta = chunk.choices[0].delta
            tool_calls = chunk.choices[0].delta.tool_calls

            # Print tool calls
            if tool_calls is not None:
                if tool_calls[0].id is not None:
                    tool["id"] = tool_calls[0].id
                    cprint(f"Tool id: {tool_calls[0].id}", "cyan")

                if tool_calls[0].function is not None:
                    tool["type"] = "function"
                    if "function" not in tool:
                        tool["function"] = {"name": "", "arguments": ""}

                    if tool_calls[0].function.name is not None:
                        tool["function"]["name"] = tool_calls[0].function.name
                        cprint(f"Tool: {tool_calls[0].function.name}", "cyan")

                    if tool_calls[0].function.arguments is not None:
                        arguments = tool_calls[0].function.arguments
                        tool["function"]["arguments"] += arguments
                        cprint(arguments, color="cyan", end="", flush=True)

            reasoning_data = getattr(delta, "reasoning_content", None)
            if reasoning_data is not None:
                reasoning.append(reasoning_data)
                cprint(reasoning_data, color="light_blue", end="", flush=True)

            content = getattr(delta, "content", None)
            if content is not None:
                response.append(content)
                cprint(content, color="green", end="", flush=True)

        # Add assistant message into the messages list
        assistant_message = {"role": "assistant", "content": "".join(response)}
        if tool:
            assistant_message["tool_calls"] = cast(Any, [tool])
        else:
            break

        # Invoke the tool
        function = globals()[tool["function"]["name"]]
        if not function:
            result = "Error: No function named " + tool["function"]["name"]
        else:
            try:
                # Parse arguments
                args_str = tool["function"]["arguments"].strip()

                # Handle empty or missing arguments
                if not args_str or args_str == "{}":
                    args_dict = {}
                else:
                    args_dict = orjson.loads(args_str)

                    # If args_dict is still a string, parse again
                    if isinstance(args_dict, str):
                        args_dict = orjson.loads(args_dict)

                result = function(**args_dict)
            except Exception as e:
                result = f"Error invoking tool: {str(e)}"
                cprint(f"{tool['function']['arguments']}", "red")

        # Add assistant message with tool call, then tool result
        messages.append(assistant_message)
        tool_result_message = {
            "role": "tool",
            "content": result,
            "tool_call_id": tool["id"],
        }
        messages.append(tool_result_message)
        cprint("\n\n[TOOL_RESULT]", "light_magenta")
        cprint(f"{tool_result_message['content']}", "yellow")

    # Append the final assistant message
    messages.append(assistant_message)
    print("\n\n")
