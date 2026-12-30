# 🛒 CPG Analytics Agent

A local, tool-using AI agent for **CPG / Retail analytics**. Ask questions in plain English and the agent routes them to the appropriate analytical tool, executes the analysis, and explains the results in business terms.

Built with **LangGraph** (agent orchestration), **MCP** (tool integration), **Ollama** (local LLM), **FastAPI** (REST API layer), and **Streamlit** (interactive frontend).

The architecture separates the user interface, API layer, and agentic analytics engine, making the solution suitable for local execution and future enterprise integration.

## ✨ Capabilities

| Capability | Tool | Method |
|---|---|---|
| **Price elasticity** (per UPC) | `calculate_price_elasticity` | Multivariate log-log regression controlling for FEATURE, DISPLAY and TPR_ONLY promotions |
| **Demand forecasting** (per category) | `_forecast_demand` | LSTM recurrent neural network and XGBoost comparison on weekly category-level aggregates with holdout evaluation (RMSE, MAPE, WAPE) |
| **Agent orchestration** | LangGraph | Dynamically routes analytical queries to the appropriate MCP tools |
| **REST API integration** | FastAPI | Exposes agent capabilities through GET and POST endpoints |
| **Interactive frontend** | Streamlit | Provides a user-friendly interface for submitting queries and viewing analytical results |

### Example questions

- *"What is the price elasticity for UPC 3000006610?"*
- *"Forecast 8 weeks of demand for BAG SNACKS."*
- *"Calculate elasticity for UPC 3000006610 and forecast COLD CEREAL for 12 weeks."*

## 🏗️ Architecture

The application follows a modular architecture with six major components, including semantic prompt retrieval:

```text
                  ┌──────────────────────┐
                  │       USER           │
                  │  Analytics Query     │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │  Streamlit Frontend  │
                  │  Interactive UI      │
                  └──────────┬───────────┘
                             │
                       HTTP POST
                             │
                             ▼
                  ┌──────────────────────┐
                  │    FastAPI Layer     │
                  │  REST API Endpoints  │
                  │  Pydantic Validation │
                  └──────────┬───────────┘
                             │
                       run_agent()
                             │
                             ▼
                  ┌──────────────────────┐
                  │ Semantic Prompt      │
                  │ Retrieval (FAISS)    │
                  │ Prompt Library (k=1) │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │   LangGraph Agent    │
                  │  Ollama LLM          │
                  │  Agent Orchestration │
                  └──────────┬───────────┘
                             │
                        MCP Tool Calls
                             │
                             ▼
                  ┌──────────────────────┐
                  │    FastMCP Server    │
                  │                      │
                  │ • Price Elasticity   │
                  │ • Demand Forecasting │
                  └──────────┬───────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │  Analytics Engine    │
                  │                      │
                  │ pandas / sklearn     │
                  │ XGBoost              │
                  │ Retail Dataset       │
                  └──────────────────────┘
```

### Agent execution workflow

The LangGraph agent follows a tool-calling execution loop:

```text
START
  |
  ▼
Agent (LLM Reasoning)
  |
  ▼
Tool Required?
  |
  ├── Yes ──▶ MCP Analytics Tool
  |                |
  |                ▼
  |          Tool Execution
  |                |
  |                ▼
  |          Return to Agent
  |                |
  |                └──────▶ Agent
  |
  └── No ───▶ Final Response
                   |
                   ▼
                  END
```

The model determines which analytical tool to invoke based on the user's query. The agent can execute multiple tools when a request requires both pricing and demand analysis.

### Dynamic prompt library and semantic retrieval

The agent uses a modular `PROMPT_LIBRARY` dictionary to maintain domain-specific instructions. Each entry contains a short semantic description and a detailed instruction block. The description and content are embedded with **Ollama `nomic-embed-text`**, indexed in an in-memory **FAISS** vector store, and retrieved according to the user's query.

Current prompt-library modules:

| Prompt module | Purpose |
|---|---|
| `price_elasticity` | Interpret price sensitivity and elasticity results |
| `demand_forecasting` | Guide category-level demand forecasting |
| `price_optimization` | Define pricing optimization objectives and constraints |
| `promotion_effectiveness` | Evaluate promotional lift, incrementality and ROI |
| `sales_performance` | Analyze sales, volume, price and growth |
| `market_share` | Assess brand/category share and competitive movement |
| `distribution_analytics` | Analyze numeric and weighted distribution |
| `sku_performance` | Evaluate SKU-level portfolio performance |
| `cannibalization` | Analyze cross-SKU demand transfer and cannibalization |
| `general_analytics` | Handle broader CPG/Retail analytics questions |

**Retrieval configuration:**

```python
prompt_retriever = prompt_vectorstore.as_retriever(
    search_kwargs={"k": 1}
)
```

With `k=1`, the retriever returns the single most similar prompt module. This keeps the dynamic system prompt compact and can reduce irrelevant instructions. A single retrieved module may not be sufficient for multi-intent questions (for example, a request combining price elasticity and demand forecasting). Evaluate retrieval on representative queries before choosing `k`; use multi-module retrieval when the query genuinely needs multiple analytical capabilities.

**Important:** A prompt-library entry describes how the agent should handle a use case; it does not create an MCP tool. The MCP server must actually register a tool before the LLM can invoke it. In the current project capability table, price elasticity and category-level demand forecasting are the implemented analytical tools. Other prompt modules are instruction templates for capabilities that can be connected as tools later.

### Prompt token counting

The project can estimate the token count of the dynamically assembled system prompt using the Hugging Face tokenizer associated with **Qwen3.5-4B**:

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")

def count_tokens(text: str) -> int:
    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )
    return len(token_ids)

system_prompt_tokens = count_tokens(final_prompt)
print(f"System prompt tokens: {system_prompt_tokens}")
```

Use the tokenizer that matches the LLM family/version being served. The Qwen3.5-4B tokenizer is not a universal tokenizer for other model families. This function estimates tokens for the supplied text; it does not necessarily include the complete serialized chat template, conversation history, or tool schemas.

For runtime usage, inspect the Ollama/LangChain response usage metadata when available. Ollama's `prompt_eval_count` reports the number of prompt tokens evaluated by the running model, while `eval_count` reports generated tokens. Runtime counts are preferable for monitoring actual inference usage.

### API architecture

FastAPI exposes the LangGraph agent as a RESTful service.

| HTTP Method | Endpoint | Description |
|---|---|---|
| GET | `/api/v1/analyze?query=...` | Executes an analytical query directly through a browser |
| POST | `/api/v1/analyze` | Accepts JSON requests from Streamlit and external applications |
| GET | `/health` | Health-check endpoint |
| GET | `/docs` | Interactive Swagger API documentation |

**Example POST request:**

```json
{
  "query": "Forecast demand for BAG SNACKS for 10 weeks"
}
```

**Example API response:**

```json
{
  "status": "success",
  "query": "Forecast demand for BAG SNACKS for 10 weeks",
  "answer": "Forecasted Demand for BAG SNACKS: ..."
}
```

The API layer invokes the existing LangGraph workflow through `run_agent()`, extracts the final AI response, and returns the result as structured JSON.

## Run the API with Docker

The API container runs FastAPI and its MCP pricing subprocess. Ollama remains a separate service; by default, Compose connects to Ollama on the host at `host.docker.internal:11434`. Ensure Ollama is running and has the configured model (`qwen-cpg`) before starting the API.

Build and start the API from the project root:

```bash
docker compose up --build
```

The dataset is excluded from the image and mounted read-only from `./data` into `/app/data`; make sure `data/dataset.csv` exists locally. The Hugging Face tokenizer cache persists in a Docker volume. Open `http://localhost:8000/docs` to use the API.

To select another Ollama model or endpoint, set `OLLAMA_MODEL` and `OLLAMA_BASE_URL` in the environment before running Compose. For example, use `OLLAMA_MODEL=qwen2.5:3b` if that is the model installed in Ollama. If Ollama is not reachable from the container, configure the host Ollama service to accept Docker-host connections without exposing it to untrusted networks.

## 📁 Project structure

```text
cpg-analytics-agent/
│
├── agent.py
│   └── LangGraph agent, system prompt, Ollama integration and CLI
│
├── api.py
│   └── FastAPI application exposing the agent through REST endpoints
│
├── app.py
│   └── Streamlit frontend for interactive analytics queries
│
├── mcp_servers/
│   ├── __init__.py
│   └── pricing.py
│       └── FastMCP server exposing analytical tools
│
├── config.yaml
│   └── Dataset path and forecasting configuration
│
├── data/
│   └── Retail dataset (git-ignored)
│
├── requirements.txt
├── .gitignore
└── README.md
```

## 🚀 Getting started

### 1. Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed and running locally
- Git

Pull the required LLM:

```bash
ollama pull qwen2.5:3b
```

### 2. Clone the repository

```bash
git clone https://github.com/harshdhiman7/cpg-analytics-agent.git

cd cpg-analytics-agent
```

### 3. Create and activate a virtual environment

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

Ensure the following packages are included in `requirements.txt`:

```text
langgraph
langchain-core
langchain-ollama
langchain-mcp-adapters
mcp
faiss-cpu
transformers
sentencepiece
fastapi
uvicorn
streamlit
requests
pandas
scikit-learn
xgboost
pyyaml
```

### 5. Add your data

Place your retail dataset inside the `data/` directory and update `config.yaml`:

```yaml
data:
  path: data/retail_data.csv
```

CSV and Excel (`.xlsx`) formats are supported.

### 6. Run the application

The project supports three execution modes.

#### Option A: Run the agent through CLI

```bash
python agent2.py
```

The CLI initializes the MCP client, discovers available analytical tools, and prompts the user for an analytics query.

#### Option B: Run through FastAPI

Start the API server:

```bash
uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

Access the following endpoints:

| Resource | URL |
|---|---|
| API root | `http://127.0.0.1:8000/` |
| Health check | `http://127.0.0.1:8000/health` |
| Swagger documentation | `http://127.0.0.1:8000/docs` |
| Analyze endpoint | `http://127.0.0.1:8000/api/v1/analyze` |

**Browser-based GET request:**

Open the following URL:

```text
http://127.0.0.1:8000/api/v1/analyze?query=Forecast%20demand%20for%20BAG%20SNACKS%20for%2010%20weeks
```

**POST request using Python:**

```python
import requests

API_URL = "http://127.0.0.1:8000/api/v1/analyze"

response = requests.post(
    API_URL,
    json={
        "query": "Forecast demand for BAG SNACKS for 10 weeks"
    },
    timeout=180
)

print(response.json())
```

#### Option C: Run through Streamlit frontend

First, start the FastAPI server in one terminal:

```bash
uvicorn api:app --reload --port 8000
```

Then, open another terminal and launch Streamlit:

```bash
streamlit run app2.py
```

The frontend will be available at:

```text
http://localhost:8501
```

Enter an analytics question in the Streamlit interface and click **Analyze**. The frontend sends the query to FastAPI, which invokes the LangGraph agent and returns the analytical response.

**Note:** FastAPI and Streamlit must both be running for the integrated frontend to work.

## 📊 Expected data schema

| Column | Used by | Notes |
|---|---|---|
| `UPC` | Elasticity | Product identifier |
| `UNITS` | Both | Units sold (target) |
| `PRICE` | Both | Shelf price |
| `BASE_PRICE` | Forecast | Regular price |
| `FEATURE`, `DISPLAY`, `TPR_ONLY` | Both | 0/1 promotion flags |
| `CATEGORY` | Forecast | Matched case-insensitively |
| `WEEK_END_DATE` | Forecast | Parseable date |
| `DESCRIPTION` | Elasticity | Optional, used as product name |

This matches the layout of the public Dunnhumby "Carbo-Loading" retail dataset.

## 🔧 Configuration

`config.yaml` controls the dataset and forecasting behavior.

| Key | Description |
|---|---|
| `data.path` | Dataset location (`.csv` or `.xlsx`) |
| `forecast.horizon` | Default horizon (weeks) when none is supplied |
| `forecast.target_variable` | Column to forecast (default `UNITS`) |
| `forecast.required_data` | Columns that must exist after aggregation |
| `forecast.data_preprocessing.missing_value_strategy` | Per-column fill: `forward_fill` or a constant |

To change the LLM, edit the `ChatOllama(...)` configuration in `agent.py`. If you change the LLM family or version, update the Hugging Face tokenizer used by the token-counting utility so that it matches the model being served.

The semantic prompt retriever currently uses `nomic-embed-text` through Ollama. The prompt modules are maintained in `PROMPT_LIBRARY`; update that dictionary when adding or revising analytical use cases.

## ⚠️ Notes & limitations

- **Forecasting is a holdout evaluation.** The model trains on all but the last *N* weeks and predicts those *N* weeks using their known price/promotion features. It measures how well the model fits recent history rather than predicting genuinely unseen future weeks.
- **Elasticity is correlational.** Positive or unusually large coefficients should not be interpreted as causal; promotions and price are often confounded.
- **Small models need guardrails.** Smaller local models can misroute tool calls. The system prompt is deliberately strict; evaluate tool-call reliability when changing the model.
- **Semantic retrieval needs evaluation.** `k=1` returns only one prompt module, so multi-intent requests may need multiple modules. Test retrieval quality with representative queries and adjust `k` or add a calibrated similarity threshold.
- **Tokenizer counts are estimates.** The Hugging Face Qwen3.5-4B tokenizer counts the provided text, while actual Ollama prompt evaluation can include chat formatting, history and tool definitions.
- The forecast tool is named `_forecast_demand` (leading underscore). If it doesn't appear under discovered MCP tools, check the server registration.
- Only category-level forecasting is currently supported.
- GET requests are convenient for browser testing, whereas POST requests are recommended for application integration.
- The current API configuration is intended for local development. Production deployment should include authentication, authorization, HTTPS, request validation, and appropriate timeout handling.
- The local Ollama model and MCP analytics server must be available for successful agent execution.

## 🗺️ Roadmap

- True out-of-sample (future) forecasting
- UPC- and brand-level forecasting
- Additional MCP servers (promotion lift, assortment)
- Structured analytical responses for downstream applications
- API authentication and production deployment
- Automated tests and CI/CD integration

## 📄 License

MIT License

Copyright (c) 2026 Harsh Dhiman

## 👨🏻‍💻 Author

**Harsh Dhiman**
