import asyncio
from typing import Annotated, TypedDict, List
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =========================================================
# 1. Define Expanded Agent State
# =========================================================

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    dynamic_system_prompt: str


# =========================================================
# 2. Modularized Prompt Components (Dynamic Knowledge Base)
# =========================================================

BASE_CORE_PROMPT = """
You are an expert CPG/Retail Analytics Agent. 
Your primary responsibility is to identify the user's intent and call the correct tool.

IMPORTANT:
When a relevant tool exists, USE THE TOOL.
Do not generate analytical results yourself.
Never simulate a tool result.
"""

FORECAST_RULE_MODULE = """
==================================================
DEMAND FORECASTING RULES
==================================================
Tool name: _forecast_demand
Required arguments: f_level, category, N

- f_level MUST equal "category"
- category MUST equal the exact category provided by the user.
- N MUST equal the integer number of forecast weeks requested.

Missing Information Handling:
- If category is missing, ask: "Which category would you like me to forecast?"
- If horizon (N) is missing, ask: "How many weeks would you like me to forecast?"
- If both are present, call _forecast_demand IMMEDIATELY.

Forecast Response Format:
Demand Forecast
- Forecast Level:
- Category:
- Forecast Horizon:
- Historical Average:
- Forecasted Average:
- Expected Volume Change:
- MAPE, RMSE, WAPE (if returned)
Business Insights (2-4 concise observations)
"""

ELASTICITY_RULE_MODULE = """
==================================================
PRICE ELASTICITY RULES
==================================================
Tool name: calculate_price_elasticity

- Identify the UPC, call calculate_price_elasticity, and interpret the result.

Elasticity Interpretation Guide:
- elasticity < -1: Relatively price-sensitive.
- -1 <= elasticity < 0: Relatively less price-sensitive.
- ~0: Little observed relationship.
- Positive: Price and demand move in the same direction (do not assume causality automatically).

Elasticity Response Format:
Price Elasticity Analysis
- UPC:
- Elasticity:
- Interpretation:
- Statistical / Model Information:
Business Insights (2-4 concise pricing observations)
"""

GENERAL_DATA_RULES = """
==================================================
DATA & STYLE RULES
==================================================
- The tools and available dataset are the source of truth. Never fabricate UPCs, categories, metrics, or values.
- Be concise, analytical, factual, and business-oriented.
- Do not expose Python code, MCP internals, or tool implementation details.
"""


# =========================================================
# 3. Dynamic Prompt Construction Node
# =========================================================

def prepare_dynamic_system_prompt(state: AgentState):
    """Analyzes user query and dynamically assembles the most relevant prompt modules."""
    messages = state["messages"]
    # Find the latest human message
    latest_query = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            latest_query = msg.content.lower()
            break
            
    # Start with core instructions and general data rules
    compiled_prompt = [BASE_CORE_PROMPT, GENERAL_DATA_RULES]
    
    # Conditionally inject domain modules based on query semantic content
    if "forecast" in latest_query or "demand" in latest_query or "weeks" in latest_query:
        compiled_prompt.append(FORECAST_RULE_MODULE)
        
    if "elastic" in latest_query or "price" in latest_query or "upc" in latest_query or "sensitivity" in latest_query:
        compiled_prompt.append(ELASTICITY_RULE_MODULE)
        
    # Fallback: if intent is ambiguous, include both tool modules
    if "forecast" not in latest_query and "demand" not in latest_query and "elastic" not in latest_query and "price" not in latest_query:
        compiled_prompt.append(FORECAST_RULE_MODULE)
        compiled_prompt.append(ELASTICITY_RULE_MODULE)
        
    final_prompt = "\n".join(compiled_prompt)
    return {"dynamic_system_prompt": final_prompt}


# =========================================================
# 4. Main Function Setup
# =========================================================

async def main():

    # -----------------------------------------------------
    # MCP Client
    # -----------------------------------------------------
    client = MultiServerMCPClient(
        {
            "price_elasticity": {
                "command": "python",
                "args": [
                    "mcp_servers/pricing.py"
                ],
                "transport": "stdio",
            }
        }
    )

    # -----------------------------------------------------
    # Discover MCP Tools
    # -----------------------------------------------------
    tools = await client.get_tools()

    print("\n========================================")
    print("DISCOVERED MCP TOOLS")
    print("========================================")
    for tool in tools:
        print(f"- {tool.name}")
    print("========================================\n")

    tool_names = [tool.name for tool in tools]
    if "_forecast_demand" not in tool_names:
        print("\nWARNING: _forecast_demand was NOT discovered.")

    # -----------------------------------------------------
    # Ollama Model & Tool Binding
    # -----------------------------------------------------
    model = ChatOllama(
        model="qwen2.5:3b",
        base_url="http://127.0.0.1:11434",
        temperature=0
    )
    model_with_tools = model.bind_tools(tools)


    # =====================================================
    # 5. Agent Node (Consumes Dynamic System Prompt)
    # =====================================================

    async def call_model(state: AgentState):
        messages = state["messages"]
        dynamic_prompt = state.get("dynamic_system_prompt", BASE_CORE_PROMPT)

        # Prepend the dynamically built SystemMessage
        messages_with_system = [SystemMessage(content=dynamic_prompt)] + list(messages)

        response = await model_with_tools.ainvoke(messages_with_system)
        return {
            "messages": [response]
        }


    # =====================================================
    # 6. Build LangGraph Workflow
    # =====================================================

    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("prepare_prompt", prepare_dynamic_system_prompt)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", ToolNode(tools))

    # Graph Edges
    workflow.add_edge(START, "prepare_prompt")
    workflow.add_edge("prepare_prompt", "agent")
    
    workflow.add_conditional_edges(
        "agent",
        tools_condition
    )
    workflow.add_edge("tools", "agent")

    app = workflow.compile()


    # =====================================================
    # 7. User Input & Execution
    # =====================================================

    prompt = input("\nAsk your pricing analytics question: ")
    print(f"\nUser prompt: {prompt}\n")

    inputs = {
        "messages": [
            HumanMessage(content=prompt)
        ]
    }

    print("\n========================================")
    print("AGENT EXECUTION")
    print("========================================")

    async for event in app.astream(
        inputs,
        stream_mode="values"
    ):
        if "messages" in event:
            message = event["messages"][-1]

            # Tool Call
            if hasattr(message, "tool_calls") and message.tool_calls:
                for tool_call in message.tool_calls:
                    print(f"\n[Invoking MCP tool: {tool_call['name']}]")
                    print("Arguments:", tool_call.get("args", {}))

            # Tool Result
            elif message.type == "tool":
                print(f"\n[Tool Result: {message.name}]")
                print(message.content)

            # Final AI Response
            elif message.content and message.type == "ai":
                print(f"\nAgent:\n{message.content}")


if __name__ == "__main__":
    asyncio.run(main())