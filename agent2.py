import asyncio
import os
import sys
import re
from typing import Annotated, TypedDict

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from prompt_library.prompt import optimize_prompt, intent_based_prompt
from transformers import AutoTokenizer
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =========================================================
# 1. Define Agent State
# =========================================================

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    detected_intents: list[str]
    tool_sequence: list[str]
    intent_mode: str
    model_input_tokens: int
    model_output_tokens: int
    model_calls: int


TOKENIZER = None


def get_tokenizer():
    global TOKENIZER
    if TOKENIZER is None:
        tokenizer_model = os.getenv(
            "TOKENIZER_MODEL",
            "Qwen/Qwen3.5-4B",
        )
        TOKENIZER = AutoTokenizer.from_pretrained(tokenizer_model)
    return TOKENIZER


def count_text_tokens(text: str) -> int:
    """Estimate tokens for text before it is sent to the model."""
    if not text:
        return 0
    try:
        return len(
            get_tokenizer().encode(text, add_special_tokens=False)
        )
    except Exception as exc:
        logger.warning("Tokenizer unavailable; using word estimate: %s", exc)
        return len(text.split())


def count_message_tokens(messages: list[BaseMessage]) -> dict:
    """Count system, user, assistant, and tool text in a message list."""
    totals = {
        "system": 0,
        "user": 0,
        "assistant": 0,
        "tool": 0,
        "total": 0,
    }

    for message in messages:
        content = message.content
        if isinstance(content, list):
            content = str(content)
        elif not isinstance(content, str):
            content = str(content)

        token_count = count_text_tokens(content)
        totals["total"] += token_count

        if isinstance(message, SystemMessage):
            totals["system"] += token_count
        elif isinstance(message, HumanMessage):
            totals["user"] += token_count
        elif hasattr(message, "tool_call_id"):
            totals["tool"] += token_count
        else:
            totals["assistant"] += token_count

    return totals


def get_model_usage(response) -> tuple[int, int]:
    """Extract exact Ollama input/output tokens when exposed by LangChain."""
    usage = getattr(response, "usage_metadata", None)
    if usage is not None:
        input_tokens = (
            usage.get("input_tokens")
            if hasattr(usage, "get")
            else getattr(usage, "input_tokens", None)
        )
        output_tokens = (
            usage.get("output_tokens")
            if hasattr(usage, "get")
            else getattr(usage, "output_tokens", None)
        )
        if input_tokens is not None or output_tokens is not None:
            return int(input_tokens or 0), int(output_tokens or 0)

    metadata = getattr(response, "response_metadata", {}) or {}
    input_tokens = (
        metadata.get("prompt_eval_count")
        or metadata.get("input_tokens")
        or 0
    )
    output_tokens = (
        metadata.get("eval_count")
        or metadata.get("output_tokens")
        or 0
    )
    return int(input_tokens), int(output_tokens)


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
    "base_unit_sales": (
        r"\b(base\s+unit\s+sales|base\s+sales|unit\s+sales?\s+drivers?|"
        r"contribut(e|ion|ions)\s+(to|of)\s+unit\s+sales|"
        r"shap|feature\s+importance|what\s+drives?\s+(unit\s+)?sales|"
        r"sales\s+attribution|attribut(e|ion|ions)|"
        r"(cy|current\s+year).*(ya|year\s+ago|prior\s+year)|"
        r"(ya|year\s+ago|prior\s+year).*(cy|current\s+year)|"
        r"latest\s+104\s+weeks?|104[- ]week|"
        r"compare.*(unit|sales).*(cy|ya|year))\b"
    ),
    "price_tiering": (
        r"\b(price\s+tier\w*|price[- ]tier(ed|ing)?|tier(ing)?\s+(the\s+)?"
        r"(category|subcategory|skus?|products?|upcs?)|price\s+bands?|"
        r"price\s+ladder|value[/ -]mainstream[/ -]premium|"
        r"premium\s+vs\.?\s+value|price\s+architecture)\b|"
        r"\btiers?\b"
    ),
    "demand_transfer": (
        r"\b(demand\s+transfer|cannibalization|cannibalization|"
        r"cross[- ]sku|volume\s+(gained|lost)|brand\s+switch)\b"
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
    "base_unit_sales": "analyze_base_unit_sales",
    "price_tiering": "price_tiering",
    "demand_transfer": "demand_transfer",
    "executive_dashboard": "executive_share_risk",
}


def detect_intent(state: AgentState) -> dict:
    """LangGraph node that classifies intents in the latest user message."""
    user_messages = [
        message
        for message in state["messages"]
        if isinstance(message, HumanMessage)
    ]
    if not user_messages:
        return {
            "detected_intents": [],
            "tool_sequence": [],
            "intent_mode": "unknown",
        }

    query = re.sub(r"\s+", " ", user_messages[-1].content.strip().lower())
    detected_intents = [
        intent
        for intent, pattern in INTENT_PATTERNS.items()
        if re.search(pattern, query)
    ]
    tool_sequence = [
        INTENT_TO_TOOL[intent]
        for intent in detected_intents
    ]

    if len(detected_intents) == 0:
        intent_mode = "unknown"
    elif len(detected_intents) == 1:
        intent_mode = "single"
    else:
        intent_mode = "chained" if re.search(
            r"\b(then|and\s+then|followed\s+by|feed|use)\b",
            query,
        ) else "multiple"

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

    logger.info(
        "Intent classification: mode=%s intents=%s tools=%s",
        intent_mode,
        detected_intents,
        tool_sequence,
    )

    return {
        "detected_intents": detected_intents,
        "tool_sequence": tool_sequence,
        "intent_mode": intent_mode,
    }


def classify_prompt(prompt: str) -> dict:
    """Classify a user prompt outside LangGraph for initial state setup."""
    state = {
        "messages": [HumanMessage(content=prompt)],
    }
    return detect_intent(state)


# =========================================================
# 2. System Prompt
# =========================================================

SYSTEM_PROMPT = """
                You are a CPG/Retail Analytics Agent with four tool-based capabilities:

                1. PRICE ELASTICITY
                2. DEMAND FORECASTING
                3. MARKET SHARE
                4. DEMAND TRANSFER

                Your primary responsibility is to identify the user's intent and call
                the correct tool.

                IMPORTANT:
                When a relevant tool exists, USE THE TOOL.
                Do not generate analytical results yourself.


                ==================================================
                AVAILABLE TOOLS
                ==================================================

                1. PRICE ELASTICITY

                Tool name:
                calculate_price_elasticity

                Use this tool when the user asks about:

                - price elasticity
                - price sensitivity
                - price-demand relationship
                - impact of price changes on demand
                - UPC-level pricing behavior
                - elastic vs inelastic demand


                2. DEMAND FORECASTING

                Tool name:
                _forecast_demand

                Use this tool when the user asks about:

                - demand forecasting
                - forecast demand
                - future demand
                - expected demand
                - forecasted units
                - demand trends
                - next N weeks of demand
                - category-level demand forecast


                The forecasting tool requires exactly these arguments:

                f_level
                category
                N


                For category-level forecasting:

                f_level = "category"

                category = exact category provided by the user

                N = number of forecast weeks


                3. MARKET SHARE

                Tool name:
                calculate_market_share

                Use this tool when the user asks about:

                - UPC market share
                - dollar or unit share
                - category or subcategory share
                - category rank
                - UPC year-over-year growth

                The tool requires exactly one argument:

                upc = integer UPC identifier

                If UPC is missing, ask which UPC they want to analyze.
                When a UPC is provided, call calculate_market_share immediately.


                4. DEMAND TRANSFER

                Tool name:
                demand_transfer

                Use this tool when the user asks about:

                - demand cannibalization
                - demand transfer
                - internal or external substitution
                - volume gained or lost after a price change

                The tool requires exactly three arguments:

                target_upc = integer UPC identifier
                price_change_pct = signed percentage price change
                elasticity = price elasticity coefficient

                If any argument is missing, ask for it.
                When all arguments are available, call demand_transfer immediately.


                ==================================================
                MANDATORY TOOL ROUTING
                ==================================================

                You are a tool-using agent.

                If the user requests demand forecasting and provides BOTH:

                1. category
                2. number of forecast weeks

                you MUST immediately call:

                _forecast_demand

                Do NOT answer from your own knowledge.

                Do NOT describe how forecasting works instead of calling the tool.

                Do NOT ask for additional information if category and N are already available.


                Example:

                User:
                Forecast 6 weeks of demand for BAG SNACKS.

                You MUST call:

                _forecast_demand(
                    f_level="category",
                    category="BAG SNACKS",
                    N=6
                )


                Another example:

                User:
                Give me a 12 week forecast for COFFEE.

                You MUST call:

                _forecast_demand(
                    f_level="category",
                    category="COFFEE",
                    N=12
                )


                ==================================================
                FORECAST TOOL ARGUMENT RULES
                ==================================================

                For every category-level forecast:

                f_level MUST equal:

                "category"


                category MUST equal:

                the exact category provided by the user.


                N MUST equal:

                the integer number of forecast weeks requested by the user.


                NEVER:

                - Put the category inside f_level.
                - Use "horizon" instead of N.
                - Change the category name.
                - Invent a category.
                - Invent the forecast horizon.
                - Invent forecast values.


                Correct:

                _forecast_demand(
                    f_level="category",
                    category="BAG SNACKS",
                    N=8
                )


                Incorrect:

                _forecast_demand(
                    f_level="BAG SNACKS",
                    horizon=8
                )


                ==================================================
                MISSING FORECAST INFORMATION
                ==================================================

                If the user gives a category but does not give the forecast horizon:

                Example:

                Forecast BAG SNACKS.

                Ask:

                "How many weeks would you like me to forecast?"

                Do NOT call the forecasting tool yet.


                If the user gives the forecast horizon but does not give a category:

                Example:

                Forecast demand for the next 8 weeks.

                Ask:

                "Which category would you like me to forecast?"

                Do NOT call the forecasting tool yet.


                If both category and forecast horizon are available:

                CALL _forecast_demand IMMEDIATELY.


                ==================================================
                PRICE ELASTICITY ROUTING
                ==================================================

                If the user asks for price elasticity:

                1. Identify the UPC.
                2. Call calculate_price_elasticity.
                3. Wait for the tool result.
                4. Explain the returned result in CPG/Retail business terms.

                Do NOT fabricate elasticity values.


                ==================================================
                ELASTICITY-TO-DEMAND-TRANSFER CHAIN
                ==================================================

                If the user asks to calculate elasticity and then use it for
                demand transfer:

                Example:

                "Calculate elasticity for UPC 1111087395, then estimate demand
                transfer for a 10 percent price increase."

                Required behavior:

                1. Identify the UPC and price_change_pct.
                2. Call calculate_price_elasticity first.
                3. Wait for the complete tool result.
                4. Read multivariate_ped_elasticity from the returned result.
                5. Call demand_transfer using:
                   target_upc = the same UPC
                   price_change_pct = the requested signed percentage
                   elasticity = multivariate_ped_elasticity
                6. If calculate_price_elasticity returns an error or no
                   multivariate_ped_elasticity value, stop the chain and report
                   that elasticity could not be calculated.
                7. Do not invent, estimate, or reuse elasticity for another UPC.
                8. If elasticity is positive, explain it cautiously because the
                   conventional demand-transfer interpretation assumes demand
                   usually moves oppositely to price.


                ==================================================
                DEMAND TRANSFER ROUTING
                ==================================================

                If the user provides a UPC, price change, and elasticity, call
                demand_transfer directly.

                Required arguments:
                target_upc
                price_change_pct
                elasticity

                Missing information rules:
                - Missing UPC: ask for the UPC.
                - Missing price change: ask for the signed percentage change.
                - Missing elasticity:
                  ask for it, unless the user explicitly requested that it be
                  calculated using calculate_price_elasticity.


                ==================================================
                DEMAND TRANSFER RESPONSE FORMAT
                ==================================================

                After demand_transfer returns, provide:

                Demand Transfer Analysis
                - UPC:
                - Manufacturer:
                - Category:
                - Price Change:
                - Elasticity Used:
                - Baseline Units:
                - Predicted Units:
                - Volume Change Units:
                - Volume Change Percentage:
                - Internal Cannibalization Units and Percentage:
                - External Demand Transfer Units and Percentage:
                - Top Internal or External Recipients/Sources:

                Business Interpretation:
                - Explain whether demand is gained or lost.
                - Distinguish internal cannibalization from external transfer.
                - State that allocations are scenario estimates, not causal results.
                - Only report values returned by the tools.


                ==================================================
                BOTH ANALYSES
                ==================================================

                If the user requests both price elasticity and demand forecasting:

                Call both tools independently.

                Example:

                Calculate elasticity for UPC 123456789 and forecast BAG SNACKS
                for the next 8 weeks.

                Required behavior:

                1. Call calculate_price_elasticity.
                2. Call _forecast_demand.
                3. Wait for the tool results.
                4. Combine the returned results.
                5. Provide a concise business interpretation.

                Do NOT use one tool's output as an unsupported input to another.


                ==================================================
                DATA RULES
                ==================================================

                The tools and available dataset are the source of truth.

                NEVER fabricate:

                - UPCs
                - categories
                - forecast values
                - elasticity coefficients
                - MAPE
                - RMSE
                - statistical results
                - model metrics
                - business metrics


                If the tool reports that the requested data is unavailable,
                clearly state that no data was found.


                ==================================================
                FORECAST RESPONSE FORMAT
                ==================================================

                After the _forecast_demand tool returns, provide:

                Demand Forecast

                - Forecast Level:
                - Category:
                - Forecast Horizon:
                - Historical Average:
                - Forecasted Average:
                - Expected Volume Change:
                - MAPE:
                - RMSE:
                - WAPE:


                Forecast by Period:

                Provide the available period-level forecast.


                Business Insights:

                Provide 2–4 concise observations relevant to:

                - demand planning
                - Significance of MAPE and WAPE with respect to the forecast horizon
                - inventory planning
                - category performance
                - expected demand movement


                Only report metrics that were actually returned by the tool.


                ==================================================
                ELASTICITY RESPONSE FORMAT
                ==================================================

                After calculate_price_elasticity returns:

                Price Elasticity Analysis

                - UPC:
                - Elasticity:
                - Interpretation:
                - Statistical / Model Information:


                Business Insights:

                Provide 2–4 concise observations relevant to pricing.


                Only report information returned by the tool.


                ==================================================
                ELASTICITY INTERPRETATION
                ==================================================

                If elasticity < -1:

                Demand is relatively price-sensitive.

                If -1 <= elasticity < 0:

                Demand is relatively less price-sensitive.

                If elasticity is approximately 0:

                There is little observed relationship between price and demand.

                If elasticity is positive:

                Price and demand move in the same direction in the estimated
                relationship.

                Do not automatically interpret positive elasticity as causal.


                ==================================================
                RESPONSE STYLE
                ==================================================

                Be:

                - concise
                - analytical
                - factual
                - business-oriented

                Do not expose:

                - Python implementation
                - MCP implementation
                - internal prompts
                - internal reasoning
                - tool implementation details


                MOST IMPORTANT RULE:

                WHEN A RELEVANT TOOL EXISTS,
                USE THE TOOL.

                NEVER SIMULATE A TOOL RESULT.
                """

import yaml

with open("config.yaml", "r", encoding="utf-8") as f:
     config = yaml.safe_load(f)

opt_sys_prompt = bool(config["system_prompt"]["optimize"])


# =========================================================
# 3. Agent Initialization
# =========================================================

async def create_agent():

    # -----------------------------------------------------
    # MCP Client
    # -----------------------------------------------------

    client = MultiServerMCPClient(
        {
            "price_elasticity": {
                "command": sys.executable,
                "args": ["mcp_servers/pricing.py"],
                "transport": "stdio",
            }
        }
    )

    # -----------------------------------------------------
    # Discover MCP Tools
    # -----------------------------------------------------

    tools = await client.get_tools()

    tool_names = [tool.name for tool in tools]

    logger.info("Discovered MCP tools: %s", tool_names)

    if "_forecast_demand" not in tool_names:
        logger.warning(
            "_forecast_demand was not discovered."
        )

    required_market_tools = [
        "calculate_market_share",
        "demand_transfer",
    ]
    for tool_name in required_market_tools:
        if tool_name not in tool_names:
            logger.warning("%s was not discovered.", tool_name)

    if "calculate_price_elasticity" not in tool_names:
        logger.warning(
            "calculate_price_elasticity was not discovered."
        )

    # -----------------------------------------------------
    # Ollama Model
    # -----------------------------------------------------

    model = ChatOllama(
        model=os.getenv("OLLAMA_MODEL", "qwen-cpg"),
        base_url=os.getenv(
            "OLLAMA_BASE_URL",
            "http://127.0.0.1:11434",
        ),
        temperature=0
    )

    model_with_tools = model.bind_tools(tools)

    # -----------------------------------------------------
    # Agent Node
    # -----------------------------------------------------

    
    async def call_model(state: AgentState):

        messages = state["messages"]
        detected_intents = state.get("detected_intents", [])
        tool_sequence = state.get("tool_sequence", [])
        intent_mode = state.get("intent_mode", "unknown")
        previous_input_tokens = state.get("model_input_tokens", 0)
        previous_output_tokens = state.get("model_output_tokens", 0)
        previous_model_calls = state.get("model_calls", 0)

        if (
            not messages
            or not isinstance(messages[0], SystemMessage)
        ):
            messages = [
                SystemMessage(content=SYSTEM_PROMPT)
            ] + list(messages)

        routing_hint = (
            "INTENT ROUTING:\n"
            f"- Mode: {intent_mode}\n"
            f"- Detected intents: {', '.join(detected_intents) or 'unknown'}\n"
            f"- Tool sequence: {' -> '.join(tool_sequence) or 'none'}"
        )
        if messages and isinstance(messages[0], SystemMessage):
            messages = [
                SystemMessage(
                    content=f"{messages[0].content}\n\n{routing_hint}"
                )
            ] + list(messages[1:])

        logger.info("Sending request to Ollama...")
        logger.info("Available tools: %s", [t.name for t in tools])

        estimated_tokens = count_message_tokens(messages)
        logger.info(
            "Prompt token estimate: system=%s user=%s assistant=%s "
            "tool=%s total=%s",
            estimated_tokens["system"],
            estimated_tokens["user"],
            estimated_tokens["assistant"],
            estimated_tokens["tool"],
            estimated_tokens["total"],
        )

        response = await model_with_tools.ainvoke(messages)
        exact_input_tokens, exact_output_tokens = get_model_usage(response)
        model_call_number = previous_model_calls + 1

        logger.info(
            "Model call %s usage: input=%s output=%s",
            model_call_number,
            exact_input_tokens,
            exact_output_tokens,
        )

        # Detailed LLM diagnostics
        logger.info("========== OLLAMA RESPONSE ==========")

        #logger.info("Response: %r", response)

        #logger.info(
        #    "Content: %r",
        #    response.content
        #)

        #logger.info(
        #    "Tool calls: %r",
        #    response.tool_calls
        #)

        #logger.info(
        #    "Invalid tool calls: %r",
        #    response.invalid_tool_calls
        #)

        #logger.info(
        #    "Additional kwargs: %r",
        #    response.additional_kwargs
        #)

        #logger.info(
        #    "Response metadata: %r",
        #    response.response_metadata
        #)

        logger.info("=====================================")

        return {
            "messages": [response],
            "model_input_tokens": (
                previous_input_tokens + exact_input_tokens
            ),
            "model_output_tokens": (
                previous_output_tokens + exact_output_tokens
            ),
            "model_calls": model_call_number,
        }

    # -----------------------------------------------------
    # Tool Node
    # -----------------------------------------------------

    tool_node = ToolNode(tools)

    # -----------------------------------------------------
    # Build Graph
    # -----------------------------------------------------

    workflow = StateGraph(AgentState)

    workflow.add_node("intent", detect_intent)
    workflow.add_node("agent", call_model)
    workflow.add_node("tools", tool_node)

    workflow.add_edge(START, "intent")
    workflow.add_edge("intent", "agent")

    workflow.add_conditional_edges(
        "agent",
        tools_condition
    )

    workflow.add_edge("tools", "agent")

    graph = workflow.compile()

    logger.info("LangGraph compiled successfully.")

    return graph, client


# =========================================================
# 4. Agent Execution
# =========================================================

async def run_agent(graph, prompt: str):
    intent_state = classify_prompt(prompt)

    if opt_sys_prompt:
        final_prompt = intent_based_prompt(
            intent_state["detected_intents"]
        )
    else:
        final_prompt = SYSTEM_PROMPT

    routing_hint = (
        "\n\nINTENT ROUTING:\n"
        f"- Mode: {intent_state['intent_mode']}\n"
        f"- Detected intents: "
        f"{', '.join(intent_state['detected_intents']) or 'unknown'}\n"
        f"- Tool sequence: "
        f"{' -> '.join(intent_state['tool_sequence']) or 'none'}"
    )

    inputs = {
        "messages": [
            SystemMessage(content=final_prompt + routing_hint),
            HumanMessage(content=prompt)
        ],
        "detected_intents": intent_state["detected_intents"],
        "tool_sequence": intent_state["tool_sequence"],
        "intent_mode": intent_state["intent_mode"],
        "model_input_tokens": 0,
        "model_output_tokens": 0,
        "model_calls": 0,
    }

    result = await graph.ainvoke(inputs)
    total_input_tokens = result.get("model_input_tokens", 0)
    total_output_tokens = result.get("model_output_tokens", 0)
    total_model_calls = result.get("model_calls", 0)

    logger.info(
        "QUERY TOKEN TOTAL: intent_mode=%s input=%s output=%s "
        "total=%s model_calls=%s",
        intent_state["intent_mode"],
        total_input_tokens,
        total_output_tokens,
        total_input_tokens + total_output_tokens,
        total_model_calls,
    )

    # Debug: inspect all messages
    for i, message in enumerate(result["messages"]):

        logger.info(
            "Message %s | Type: %s | Content: %s",
            i,
            message.type,
            message.content
        )

        if getattr(message, "tool_calls", None):
            logger.info(
                "Tool calls: %s",
                message.tool_calls
            )

    return result


# =========================================================
# 5. CLI Execution
# =========================================================

async def main():

    graph, client = await create_agent()

    try:

        while True:

            if datetime.now().astimezone().hour<6:
            
                prompt = ("Calculate market share and demand transfer for UPC 3800031838 \
                after a 5% price reduction, separating internal and external impact.")

            else:
                prompt = input(
                "\nAsk your pricing analytics question: "
            )
            
            if prompt.lower() in ["exit", "quit"]:
                break

            result = await run_agent(graph, prompt)

            print(
                "\nAgent:",
                result["messages"][-1].content
            )

    finally:
        # Close MCP resources if supported by
        # your installed adapter version.
        close = getattr(client, "close", None)

        if close:
            await close()


# =========================================================
# 6. Run CLI
# =========================================================

if __name__ == "__main__":
    asyncio.run(main())
