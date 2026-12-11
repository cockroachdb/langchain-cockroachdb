# Tracing with Langfuse

[Langfuse](https://langfuse.com) is an open source platform for tracing and evaluating LLM applications. When an application keeps its vectors and its conversation memory in CockroachDB through this package, Langfuse shows what each request did: the documents the retriever pulled out of CockroachDB, the prompt that went to the model, what the call cost, and which conversation it was part of.

Nothing in langchain-cockroachdb has to change for this. Langfuse listens on LangChain's callbacks, so a search made through a retriever (`vectorstore.as_retriever()`) shows up in the trace like any other retriever call. A direct call such as `asimilarity_search()` does not go through callbacks and is not traced. The checkpointer has no span of its own. What it loads from CockroachDB shows up as the earlier messages in the model call's input.

This page is about tracing an application that uses CockroachDB. It does not cover Langfuse's own database. For LangChain's own platform, see [Tracing with LangSmith](langsmith.md).

## What a trace looks like

One turn of the agent built below shows up in Langfuse like this:

```text
LangGraph                       the whole turn
└── answer                      the graph node
    ├── CockroachDB retriever   the vector search, with the documents it returned
    └── ChatOpenAI              the model call, with tokens and cost
```

The trace also carries a user id, tags, and a session id that ties it to the other turns of the same conversation.

Here is the first turn in Langfuse, with the retriever selected:

[![The first turn's trace in Langfuse. The tree shows the answer node, the CockroachDB retriever and the ChatOpenAI call, and the retriever's output shows the two documents read from CockroachDB.](../assets/langfuse-trace.png)](../assets/langfuse-trace.png)

## Installation

```bash
pip install langchain-cockroachdb langgraph langfuse langchain langchain-openai
```

Langfuse's v5 SDK needs Python 3.11 or later. On Python 3.10 pip installs v4 instead. It works with the code on this page, and it is the reason `langchain` is in the list.

## Configuration

Langfuse reads its keys from the environment. Copy them from the project settings in [Langfuse Cloud](https://cloud.langfuse.com) or in your own Langfuse deployment.

```bash
export LANGFUSE_PUBLIC_KEY="pk-lf-..."
export LANGFUSE_SECRET_KEY="sk-lf-..."
# US: https://us.cloud.langfuse.com, or your own host
export LANGFUSE_BASE_URL="https://cloud.langfuse.com"
export OPENAI_API_KEY="sk-..."
export COCKROACHDB_URL="cockroachdb://root@localhost:26257/defaultdb?sslmode=disable"
```

## Build the agent

The snippets on this page use `await` at the top level, so run them in a notebook or in `python -m asyncio`. `examples/langfuse_tracing.py` has the same program as a script.

Each turn, the agent searches CockroachDB for context and then answers. The documents go into an `AsyncCockroachDBVectorStore`.

```python
import os

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langchain_cockroachdb import AsyncCockroachDBVectorStore, CockroachDBEngine

CONNECTION_STRING = os.environ["COCKROACHDB_URL"]
TABLE_NAME = "langfuse_demo_docs"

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

# The name is what the retriever span is called in a trace.
retriever = vectorstore.as_retriever(name="CockroachDB retriever", search_kwargs={"k": 2})
model = ChatOpenAI(model="gpt-5-mini")
```

Give the retriever a name. Without one the span is called `VectorStoreRetriever`, which tells you nothing about where the search ran.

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

The node hands `config` to the retriever and to the model. That is how the Langfuse callback reaches them. On Python 3.11 and later LangChain passes the config to nested async calls by itself. On 3.10 it cannot, so pass it explicitly.

## Attach the callback handler

Create one `CallbackHandler` and put it in the config you invoke the graph with:

```python
import uuid

from langfuse.langchain import CallbackHandler

handler = CallbackHandler()

# One id names both the LangGraph thread and the Langfuse session.
session_id = f"thread-{uuid.uuid4().hex[:8]}"
config = {"configurable": {"thread_id": session_id}, "callbacks": [handler]}
```

Each `ainvoke` made with this config becomes one trace in Langfuse.

## Sessions, users and tags

LangGraph's `thread_id` tells the checkpointer which conversation to load from CockroachDB. Langfuse has the same idea and calls it a session. Use one id for both, and the turns that share memory are the turns Langfuse groups together.

`propagate_attributes` sets the session, the user and any tags on every trace started inside it. The graph is compiled with `AsyncCockroachDBSaver`, so the conversation is saved in CockroachDB after every turn:

```python
from langchain_core.messages import HumanMessage
from langfuse import propagate_attributes

from langchain_cockroachdb import AsyncCockroachDBSaver

questions = [
    "What happens to my data when a CockroachDB node fails?",
    "What did I just ask you about?",
]

async with AsyncCockroachDBSaver.from_conn_string(CONNECTION_STRING) as saver:
    await saver.setup()
    app = graph.compile(checkpointer=saver)

    with propagate_attributes(
        user_id="demo-user",
        session_id=session_id,
        tags=["cockroachdb", "langchain"],
    ):
        for question in questions:
            result = await app.ainvoke({"messages": [HumanMessage(question)]}, config)
            print(result["messages"][-1].content)
```

The second question only makes sense with the first one in memory. The checkpointer reads it back from CockroachDB, and in Langfuse the two traces sit side by side in one session.

[![A session in Langfuse with two traces. Each has the answer node, the CockroachDB retriever and the ChatOpenAI call.](../assets/langfuse-session.png)](../assets/langfuse-session.png)

## Scores

A score attaches a rating to a trace, for example a thumbs-up from the person who asked. The handler remembers the id of the last trace it recorded:

```python
from langfuse import get_client

langfuse = get_client()
langfuse.create_score(
    trace_id=handler.last_trace_id,
    name="user-feedback",
    value=1,
    data_type="NUMERIC",
)
langfuse.flush()
```

Langfuse sends data in the background. A script that exits straight away can exit before the last batch has gone out, so call `flush()` before it ends. A long-running service does not need to.

The score shows at the top of the trace. This is the second turn, with the model call selected. Its input holds the first answer, which the checkpointer read back from CockroachDB:

[![The second turn's trace in Langfuse, with a user-feedback score of 1.00 at the top. The ChatOpenAI call's input shows the system prompt, the user message and the first answer.](../assets/langfuse-score.png)](../assets/langfuse-score.png)

## Trying it

`examples/langfuse_tracing.py` is the whole program. It runs with no keys at all: without a working `OPENAI_API_KEY` it uses fake models, and without Langfuse keys it skips tracing. It starts by printing whether tracing is on and which models it is using. With the keys set, the same script sends two traces in one session, scores the second, and prints a link to it.

```bash
python examples/langfuse_tracing.py
```

The first run can be slow on a multi-region cluster, because `setup()` has to create the checkpoint tables. On a three-region test cluster it took about two minutes. Later runs take seconds.
