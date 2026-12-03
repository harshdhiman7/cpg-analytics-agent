
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from agent2 import create_agent, run_agent

agent_graph = None
mcp_client = None


@asynccontextmanager
async def lifespan(app: FastAPI):

    global agent_graph, mcp_client

    # Initialize existing LangGraph agent
    agent_graph, mcp_client = await create_agent()

    yield

    agent_graph = None

    close = getattr(mcp_client, "close", None)

    if close:
        await close()


app = FastAPI(
    title="CPG Analytics Agent API",
    description="Agentic Pricing and Demand Intelligence",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/")
async def root():

    return {
        "message": "Welcome to CPG Analytics Agent API",
        "status": "running",
        "documentation": "/docs",
        "health": "/health"
    }

class AnalyticsRequest(BaseModel):

    query: str = Field(
        ...,
        min_length=3,
        max_length=5000
    )


@app.get("/health")
async def health():

    return {
        "status": "healthy",
        "agent_initialized": agent_graph is not None
    }



import logging
from fastapi import HTTPException

logger = logging.getLogger(__name__)



@app.post("/api/v1/analyze")
async def analyze(request: AnalyticsRequest):

    if agent_graph is None:
        raise HTTPException(
            status_code=503,
            detail="Agent not initialized"
        )

    # Step 1: Execute LangGraph
    logger.info("STEP 1: Received query: %s", request.query)
    try:

        logger.info("STEP 2: Invoking LangGraph....")
        result = await run_agent(
            agent_graph,
            request.query
        )

        logger.info("STEP 3: LangGraph execution completed")

        logger.info(
        "STEP 4: Total messages: %s",
        len(result.get("messages", []))
        )

    except Exception as exc:

        logger.exception("AGENT EXECUTION ERROR")

        raise HTTPException(
            status_code=500,
            detail="LangGraph execution failed"
        ) from exc

    # Step 2: Extract final AI response
    messages = result.get("messages", [])

    final_message = next(
        (
            msg for msg in reversed(messages)
            if msg.type == "ai"
            and msg.content
            and not getattr(msg, "tool_calls", None)
        ),
        None
    )

    # Step 3: Log message history if response is empty
    if final_message is None:

        logger.error(
            "No final AI response. Message history: %s",
            [
                {
                    "type": msg.type,
                    "content": str(msg.content)[:500],
                    "tool_calls": getattr(
                        msg, "tool_calls", []
                    )
                }
                for msg in messages
            ]
        )

        raise HTTPException(
            status_code=500,
            detail="LangGraph completed without a final AI response"
        )

    # Step 4: Return response
    return {
        "status": "success",
        "query": request.query,
        "answer": final_message.content
    }

from fastapi import Query


@app.get("/api/v1/analyze")
async def analyze_get(
    query: str = Query(
        ...,
        description="Enter your analytics query"
    )
):

    if agent_graph is None:
        raise HTTPException(
            status_code=503,
            detail="Agent not initialized"
        )

    logger.info("STEP 1: Received GET query: %s", query)

    try:
        logger.info("STEP 2: Invoking LangGraph...")

        result = await run_agent(
            agent_graph,
            query
        )

        logger.info("STEP 3: LangGraph execution completed")

    except Exception as exc:
        logger.exception("AGENT EXECUTION ERROR")

        raise HTTPException(
            status_code=500,
            detail="LangGraph execution failed"
        ) from exc

    # Extract final AI response
    messages = result.get("messages", [])

    final_message = next(
        (
            msg for msg in reversed(messages)
            if msg.type == "ai"
            and msg.content
            and not getattr(msg, "tool_calls", None)
        ),
        None
    )

    if final_message is None:
        logger.error("No final AI response found")

        raise HTTPException(
            status_code=500,
            detail="LangGraph completed without a final AI response"
        )

    return {
        "status": "success",
        "query": query,
        "answer": final_message.content
    }
