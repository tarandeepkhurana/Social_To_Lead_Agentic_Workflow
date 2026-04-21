# Social-To-Lead-Agentic-Workflow

A conversational AI agent for AutoStream that converts social media conversations into qualified leads. Built with LangChain + LangGraph for ServiceHive's Inflx platform.

---

## Setup

```bash
git clone https://github.com/tarandeepkhurana/Social_To_Lead_Agentic_Workflow.git
cd Social_To_Lead_Agentic_Workflow

python -m venv venv
source venv/bin/activate     # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# Add your OpenAI API key to .env
```

---

## Run

```bash
python main.py           # interactive multi-turn chat
```

---

## Project Structure

```
inflx-social-lead-agent/
├── main.py               # CLI entry point
├── agent/
│   ├── graph.py          # LangGraph agent (nodes + edges)
│   └── state.py          # AgentState schema
├── tools/
│   └── lead_tools.py     # mock_lead_capture tool
│   └── retriever.py      # retrieval of knowledge base
├── config/
│   └── settings.py       # Paths, model, RAG config
└── data/
    └── knowledge_base.md # AutoStream pricing, features, policies
```

---

## Architecture

**Why LangGraph:** LangGraph gives explicit control over the agent's execution flow as a directed graph. This matters for a lead capture agent because the sequence — classify intent → retrieve context → respond → collect fields → call tool — must be deterministic and inspectable. A plain ReAct loop would conflate all of this into one opaque step.

**How state is managed:** AgentState is a typed dictionary passed through every graph node. It holds the full message history (so the LLM has memory across all turns), the classified intent of the current turn, incrementally collected lead fields (name, email, platform), and a lead_captured flag. State is never reset between turns — the CLI passes the full accumulated state into every agent.invoke() call, giving the agent genuine multi-turn memory.

**Nodes:**

1. classify_intent — lightweight LLM call to label the turn (greeting / inquiry / high_intent)
2. rag_node — loads the full knowledge base from a local Markdown file and injects it into the system prompt; skipped for greetings.
3. agent_node — main LLM with tool bound; receives intent + RAG context + lead state in system prompt
4. tools → update_lead_info — executes mock_lead_capture, then persists lead fields back into state

---

## WhatsApp Deployment via Webhooks

To deploy this agent on WhatsApp using the WhatsApp Business API:

1. **Webhook endpoint:** Build a FastAPI server with a POST /webhook route. WhatsApp sends incoming messages as JSON payloads to this endpoint.

2. **Session management:** Replace in-memory AgentState with Redis keyed by the user's phone number. On each message: load state → run graph turn → save state.

3. **Send reply:** After agent.invoke(), send the response using the WhatsApp Cloud API (POST to graph.facebook.com).

4. **Webhook verification:** WhatsApp requires a GET /webhook route that responds to the hub.challenge handshake during setup.

5. **Lead capture:** Replace mock_lead_capture's print() with a real CRM API call (HubSpot, Salesforce, Airtable).

```
WhatsApp → POST /webhook → load state (Redis)
         → agent.invoke() → save state (Redis)
         → WhatsApp Cloud API → reply to user
```
