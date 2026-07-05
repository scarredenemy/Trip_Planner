import os
import json
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_core.messages import ToolMessage

from dotenv import load_dotenv

load_dotenv()


@tool
def search_flights(destination: str, budget: str) -> list[dict]:
    """Search for flights to a destination within a given budget (USD)."""
    budget_val = float(budget)
    return [
        {"airline": "SkyWays", "price": 320, "duration": "6h 20m"},
        {"airline": "BudgetAir", "price": 210, "duration": "9h 45m"},
    ]

@tool
def search_hotels(destination: str, budget: str) -> list[dict]:
    """Search for hotels in a destination within a given nightly budget (USD)."""
    budget_val = float(budget)
    return [
        {"name": "City Center Inn", "price_per_night": 60, "rating": 4.2},
        {"name": "Backpacker Hostel", "price_per_night": 25, "rating": 3.9},
    ]


tools = [search_flights, search_hotels]
tools_by_name = {t.name: t for t in tools}

llm = ChatGroq(model="llama-3.3-70b-versatile")
llm_with_tools = llm.bind_tools(tools)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a trip-planning agent. Use the available tools to "
            "gather flight and hotel info before giving the user a final "
            "itinerary. Once you have enough information, reply with a "
            "clear day-by-day plan and stop calling tools.",
        ),
        ("human", "{input}"),
    ]
)


def run(request: str, max_turns: int = 4):
    messages = prompt.format_messages(input=request)

    for _ in range(max_turns):
        response = llm_with_tools.invoke(messages)
        messages.append(response)

        if not response.tool_calls:
            return response.content

        for call in response.tool_calls:
            print(f"[agent] calling tool: {call['name']}({call['args']})")
            tool_fn = tools_by_name[call["name"]]
            result = tool_fn.invoke(call["args"])
            messages.append(
                ToolMessage(content=json.dumps(result), tool_call_id=call["id"])
            )

    return "Max turns reached without a final answer."


if __name__ == "__main__":
    request = (
        "Plan a 3-day trip to Lisbon for one person with a total budget "
        "of $600, including flights, a place to stay, and a few things to do."
    )
    result = run(request)
    print("\n=== FINAL ITINERARY ===\n")
    print(result)