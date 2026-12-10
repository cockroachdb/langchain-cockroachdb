# Tracing with LangSmith

[LangSmith](https://smith.langchain.com) is LangChain's platform for tracing and evaluating LLM applications. When an application keeps its vectors and its conversation memory in CockroachDB through this package, LangSmith shows what each request did: the documents the retriever pulled out of CockroachDB, the prompt that went to the model, what the call cost, and which conversation it was part of.

Nothing in langchain-cockroachdb has to change for this, and there is no callback handler to attach. LangChain and LangGraph send their runs to LangSmith by themselves once tracing is switched on with environment variables. A search made through a retriever (`vectorstore.as_retriever()`) shows up in the trace like any other retriever call. A direct call such as `asimilarity_search()` is not traced by itself, but [a decorator adds it](#trace-a-direct-search). The checkpointer has no run of its own. What it loads from CockroachDB shows up as the earlier messages in the model call's input.

This page is about tracing an application that uses CockroachDB. For the open source alternative, see [Tracing with Langfuse](langfuse.md).

## What a trace looks like

One turn of the agent built below shows up in LangSmith like this:

```text
LangGraph                       the whole turn
└── answer                      the graph node
    ├── CockroachDB retriever   the vector search, with the documents it returned
    └── ChatOpenAI              the model call, with tokens and cost
```

The trace also carries a user id and tags, and LangSmith puts it in a thread with the other turns of the same conversation.

Here is a conversation of three turns in LangSmith, with the second turn open:

[![A thread of three turns in LangSmith. The second turn is open and shows the answer node, the CockroachDB retriever and the ChatOpenAI call.](../assets/langsmith-thread.png)](../assets/langsmith-thread.png)

## Installation

```bash
pip install -U langchain-cockroachdb langgraph langchain-openai "langsmith>=0.14.9"
```

The `langsmith` SDK comes with LangChain, so it is usually installed already. Sending traces to an agent, as this page does, needs version 0.14.9 or later. The newest SDK needs Python 3.11. On Python 3.10 pip installs 0.14.x, which works with the code on this page.

## Configuration

In LangSmith every trace belongs to an agent and to one of its environments. [Create an agent](https://docs.langchain.com/langsmith/create-an-agent) for the application once, and [create an API key](https://docs.langchain.com/langsmith/create-account-api-key). Then set the environment:

```bash
export LANGSMITH_TRACING=true
export LANGSMITH_API_KEY="lsv2_..."
# The agent's ID, not its display name
export LANGSMITH_AGENT_ID="support-agent"
# One of local, development, staging and production
export LANGSMITH_AGENT_ENVIRONMENT="local"
export OPENAI_API_KEY="sk-..."
export COCKROACHDB_URL="cockroachdb://root@localhost:26257/defaultdb?sslmode=disable"
```

Set both agent variables. With only one of them the SDK warns and sends nothing. An account outside the US region also sets `LANGSMITH_ENDPOINT`, for example to `https://eu.api.smith.langchain.com` in the EU.

## Build the agent

The snippets on this page use `await` at the top level, so run them in a notebook or in `python -m asyncio`. `examples/langsmith_tracing.py` has the same program as a script.

Each turn, the agent searches CockroachDB for context and then answers. The documents go into an `AsyncCockroachDBVectorStore`.

```python
import os

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langchain_cockroachdb import AsyncCockroachDBVectorStore, CockroachDBEngine

CONNECTION_STRING = os.environ["COCKROACHDB_URL"]
TABLE_NAME = "langsmith_demo_docs"

engine = CockroachDBEngine.from_connection_string(CONNECTION_STRING)
await engine.ainit_vectorstore_table(
    table_name=TABLE_NAME,
    vector_dimension=1536,
    drop_if_exists=True,
)
vectorstore = AsyncCockroachDBVectorStore(
    engine=engine,
    embeddings=OpenAIEmbeddings(model="text-embedding-3-small"),
    collection_name=TABLE_NAME,
)
await vectorstore.aadd_texts(
    [
        "By default CockroachDB keeps three replicas of every range and uses Raft consensus, "
        "so a cluster of three or more nodes can lose one without losing data.",
        "CockroachDB stores embeddings in VECTOR columns and can index them for "
        "approximate nearest-neighbor search.",
    ]
)

# The name is what the retriever run is called in a trace.
retriever = vectorstore.as_retriever(name="CockroachDB retriever", search_kwargs={"k": 2})
model = ChatOpenAI(model="gpt-5-mini")
```

Give the retriever a name. Without one the run is called `VectorStoreRetriever`, which tells you nothing about where the search ran.

The graph has a single node:

```python
from typing import Any

from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import START, MessagesState, StateGraph


async def answer(state: MessagesState, config: RunnableConfig) -> dict[str, Any]:
    question = str(state["messages"][-1].content)
    docs = await retriever.ainvoke(question, config)
    context = "\n".join(doc.page_content for doc in docs)
    prompt = SystemMessage(f"Answer briefly, using this context where it helps:\n{context}")
    reply = await model.ainvoke([prompt, *state["messages"]], config)
    return {"messages": [reply]}


graph = StateGraph(MessagesState)
graph.add_node("answer", answer)
graph.add_edge(START, "answer")
```

The node hands `config` to the retriever and to the model. That is how their runs join the node's trace. On Python 3.11 and later LangChain passes the config to nested async calls by itself. On 3.10 it cannot, so pass it explicitly.

## Threads, users and tags

LangGraph's `thread_id` tells the checkpointer which conversation to load from CockroachDB. LangSmith groups traces into threads by the same name, a `thread_id` in a run's metadata, and LangGraph copies the `thread_id` from the config into the metadata of every run. So the turns that share memory are the turns LangSmith shows as one thread, with no extra code.

Other metadata and tags go in the config, and every run of the turn inherits them. The graph is compiled with `AsyncCockroachDBSaver`, so the conversation is saved in CockroachDB after every turn:

```python
import langsmith as ls
from langchain_core.messages import HumanMessage

from langchain_cockroachdb import AsyncCockroachDBSaver

# One id names both the LangGraph thread and the LangSmith thread.
thread_id = str(ls.uuid7())

questions = [
    "What happens to my data when a CockroachDB node fails?",
    "What did I just ask you about?",
]
run_ids = []

async with AsyncCockroachDBSaver.from_conn_string(CONNECTION_STRING) as saver:
    await saver.setup()
    app = graph.compile(checkpointer=saver)

    for question in questions:
        run_ids.append(ls.uuid7())
        config = {
            "configurable": {"thread_id": thread_id},
            "run_id": run_ids[-1],
            "metadata": {"user_id": "demo-user"},
            "tags": ["cockroachdb", "langchain"],
        }
        result = await app.ainvoke({"messages": [HumanMessage(question)]}, config)
        print(result["messages"][-1].content)
```

Each `ainvoke` becomes one trace, and the `run_id` in its config becomes the id of that trace. LangSmith recommends UUID v7 for these ids, and `ls.uuid7()` makes them.

The second question only makes sense with the first one in memory. The checkpointer reads it back from CockroachDB, and in LangSmith the two traces sit in one thread.

## Feedback

Feedback attaches a rating to a trace, for example a thumbs-up from the person who asked. LangSmith files it under the agent environment, so look that up first:

```python
client = ls.Client()
agent = ls.agent_address(
    os.environ["LANGSMITH_AGENT_ID"], os.environ["LANGSMITH_AGENT_ENVIRONMENT"]
)
project = await client.sessions.resolve(**agent)

client.create_feedback(
    key="user-feedback",
    score=1,
    trace_id=run_ids[-1],
    session_id=project.session_id,
)
```

## Trace a direct search

A retriever returns documents without their distances. To get the distances you call `asimilarity_search_with_score()` on the vector store yourself, and that call is not traced. LangSmith's `traceable` decorator turns it into a run:

```python
@ls.traceable(run_type="retriever", name="CockroachDB search with distances")
async def scored_search(question: str, config: RunnableConfig) -> list[dict[str, Any]]:
    found = await vectorstore.asimilarity_search_with_score(question, k=2)
    return [
        {"page_content": doc.page_content, "type": "Document", "metadata": {"distance": distance}}
        for doc, distance in found
    ]
```

With `run_type="retriever"` and documents in this form, LangSmith shows the result the way it shows a retriever's. The function does not use `config`. Passing it ties the run to the node that called it. On Python 3.11 and later that happens without it. On 3.10 the search would start a trace of its own.

A node that searches this way, and one more turn of the same conversation:

```python
async def answer_with_distances(state: MessagesState, config: RunnableConfig) -> dict[str, Any]:
    question = str(state["messages"][-1].content)
    docs = await scored_search(question, config=config)
    context = "\n".join(doc["page_content"] for doc in docs)
    prompt = SystemMessage(f"Answer briefly, using this context where it helps:\n{context}")
    reply = await model.ainvoke([prompt, *state["messages"]], config)
    return {"messages": [reply]}


direct_graph = StateGraph(MessagesState)
direct_graph.add_node("answer", answer_with_distances)
direct_graph.add_edge(START, "answer")

async with AsyncCockroachDBSaver.from_conn_string(CONNECTION_STRING) as saver:
    direct_app = direct_graph.compile(checkpointer=saver)
    config = {
        "configurable": {"thread_id": thread_id},
        "metadata": {"user_id": "demo-user"},
        "tags": ["cockroachdb", "langchain"],
    }
    question = "Can CockroachDB search embeddings?"
    result = await direct_app.ainvoke({"messages": [HumanMessage(question)]}, config)
    print(result["messages"][-1].content)
```

This turn lands in the same thread, and its trace has `CockroachDB search with distances` where the retriever was.

## What LangSmith receives

A trace holds the inputs and outputs of each run: the question, the documents read from CockroachDB, the prompt and the answer. If that content must stay in your environment, set two more variables:

```bash
export LANGSMITH_HIDE_INPUTS=true
export LANGSMITH_HIDE_OUTPUTS=true
```

LangSmith then gets the runs, their timing and their token counts, with empty inputs and outputs. [Its docs](https://docs.langchain.com/langsmith/mask-inputs-outputs) cover finer control.

## Before the program ends

LangSmith sends traces and feedback in the background. A script that exits straight away can exit before the last batch has gone out, so wait for both. A long-running service does not need to.

```python
from langchain_core.tracers.langchain import wait_for_all_tracers

wait_for_all_tracers()
client.flush()
```

## Trying it

`examples/langsmith_tracing.py` is the whole program. It runs with no keys at all: without a working `OPENAI_API_KEY` it uses fake models, and without the LangSmith settings it sends nothing. It starts by printing whether tracing is on and which models it is using. With the settings in place, the same script sends three traces in one thread, leaves feedback on the last, and prints a link to it.

```bash
python examples/langsmith_tracing.py
```

On the agent's Tracing page in LangSmith, each turn is one trace:

[![The Tracing page in LangSmith, listing one trace per turn with its input, its output and how long it took.](../assets/langsmith-traces.png)](../assets/langsmith-traces.png)

The agent's overview adds up the traces, how long they took and what the model calls cost:

[![The agent's overview in LangSmith: trace count, latency, cost and spend by model.](../assets/langsmith-overview.png)](../assets/langsmith-overview.png)

The first run can be slow on a multi-region cluster, because `setup()` has to create the checkpoint tables. On a three-region test cluster it took a few minutes. Later runs take seconds.
