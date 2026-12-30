import asyncio
import logging
import re
import sys
from typing import Annotated, TypedDict

import yaml
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from prompt_library.prompt import intent_based_prompt


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    detected_intents: list[str]
    tool_sequence: list[str]
    intent_mode: str


INTENT_PATTERNS = {
    "price_elasticity": (
        r"\b(price\s+elasticity|elasticity|price\s+sensitivity|"
        r"elastic\s+vs\s+inelastic)\b"
    ),
    "demand_forecasting": (
        r"\b(demand\s+forecast|forecast\s+demand|forecast(ed)?\s+units|"
        r"future\s+demand|demand\s+trend|next\s+\d+\s+weeks)\b"
    ),
    "market_share": (
        r"\b(market\s+share|unit\s+share|dollar\s+share|"
        r"category\s+rank|competitor\s+share)\b"
    ),
    "demand_transfer": (
        r"\b(demand\s+transfer|cannibalization|cross[- ]sku|"
        r"volume\s+(gained|lost)|brand\s+switch)\b"
    ),
    "executive_dashboard": (
        r"\b(executive|next\s+quarter|threatens?\s+(share|category)|"
        r"share\s+risk|what\s+is\s+at\s+risk|risk\s+to\s+share)\b"
    ),
}

INTENT_TO_TOOL = {
    "price_elasticity": "calculate_price_elasticity",
    "demand_forecasting": "_forecast_demand",
    "market_share": "calculate_market_share",
    "demand_transfer": "demand_transfer",
    "executive_dashboard": "executive_share_risk",
}


def detect_intent(prompt: str) -> dict:
    """Detect one or more analytics intents in a user prompt."""
    query = re.sub(r"\s+", " ", prompt.strip().lower())
    detected_intents = [
        intent
        for intent, pattern in INTENT_PATTERNS.items()
        if re.search(pattern, query)
    ]

    tool_sequence = [
        INTENT_TO_TOOL[intent]
        for intent in detected_intents
    ]

    if not detected_intents:
        intent_mode = "unknown"
    elif len(detected_intents) == 1:
        intent_mode = "single"
    elif re.search(
        r"\b(then|and\s+then|followed\s+by|feed|use)\b",
        query,
    ):
        intent_mode = "chained"
    else:
        intent_mode = "multiple"

    if intent_mode == "chained":
        if (
            "price_elasticity" in detected_intents
            and "demand_transfer" in detected_intents
        ):
            tool_sequence = [
                "calculate_price_elasticity",
                "demand_transfer",
            ]
        elif (
            "price_elasticity" in detected_intents
            and "demand_forecasting" in detected_intents
        ):
            tool_sequence = [
                "calculate_price_elasticity",
                "_forecast_demand",
            ]

    return {
        "detected_intents": detected_intents,
        "tool_sequence": tool_sequence,
        "intent_mode": intent_mode,
    }


async def create_agent():
    client = MultiServerMCPClient(
        {
            "pricing": {
                "command": sys.executable,
                "args": ["mcp_servers/pricing.py"],
                "transport": "stdio",
            }
        }
    )

    tools = await client.get_tools()
    tool_names = [tool.name for tool in tools]
    logger.info("Discovered MCP tools: %s", tool_names)

    required_tools = {
        "calculate_price_elasticity",
        "calculate_market_share",
        "_forecast_demand",
        "demand_transfer",
    }
    for tool_name in sorted(required_tools.difference(tool_names)):
        logger.warning("MCP tool not discovered: %s", tool_name)

    model = ChatOllama(
        model="qwen3.5:4b",
        base_url="http://127.0.0.1:11434",
        temperature=0,
    )
    model_with_tools = model.bind_tools(tools)

    async def call_model(state: AgentState):
        intent_hint = (
            "INTENT ROUTING:\n"
            f"- Mode: {state['intent_mode']}\n"
            f"- Detected intents: "
            f"{', '.join(state['detected_intents']) or 'unknown'}\n"
            f"- Tool sequence: "
            f"{' -> '.join(state['tool_sequence']) or 'none'}"
        )

        messages = list(state["messages"])
        if messages and isinstance(messages[0], SystemMessage):
            messages = [
                SystemMessage(
                    content=f"{messages[0].content}\n\n{intent_hint}"
                )
            ] + messages[1:]
        else:
            messages = [
                SystemMessage(content=intent_hint),
                *messages,
            ]

        return {
            "messages": [
                await model_with_tools.ainvoke(messages)
            ]
        }

    tool_node = ToolNode(tools)

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", tool_node)
    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges("agent", tools_condition)
    workflow.add_edge("tools", "agent")

    return workflow.compile(), client


async def run_agent(graph, prompt: str) -> dict:
    intent_state = detect_intent(prompt)
    use_intent_prompts = True

    try:
        with open("config.yaml", "r", encoding="utf-8") as file:
            use_intent_prompts = bool(
                yaml.safe_load(file)["system_prompt"]["optimize"]
            )
    except (FileNotFoundError, KeyError, TypeError):
        use_intent_prompts = False

    if use_intent_prompts:
        system_prompt = intent_based_prompt(
            intent_state["detected_intents"]
        )
    else:
        system_prompt = (
            "You are a CPG/Retail analytics assistant. "
            "Use the available MCP tools for factual calculations."
        )

    result = await graph.ainvoke(
        {
            "messages": [
                SystemMessage(content=system_prompt),
                HumanMessage(content=prompt),
            ],
            "detected_intents": intent_state["detected_intents"],
            "tool_sequence": intent_state["tool_sequence"],
            "intent_mode": intent_state["intent_mode"],
        }
    )
    return result


async def main():
    graph, client = await create_agent()

    try:
        print("CPG/Retail Analytics Agent")
        print("Type 'exit' or 'quit' to stop.\n")

        while True:
            prompt = input("Your question: ").strip()
            if prompt.lower() in {"exit", "quit"}:
                break
            if not prompt:
                continue

            try:
                result = await run_agent(graph, prompt)
                final_message = result["messages"][-1]
                if isinstance(final_message, AIMessage):
                    print(f"\nAgent: {final_message.content}\n")
            except Exception as exc:
                print(f"\nError: {exc}\n")
    finally:
        close = getattr(client, "close", None)
        if close:
            await close()


if __name__ == "__main__":
    asyncio.run(main())
