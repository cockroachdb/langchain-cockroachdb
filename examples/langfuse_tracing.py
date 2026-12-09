"""Trace a retrieval agent on CockroachDB with Langfuse.

A small question-answering graph that keeps both its vectors and its
conversation memory in CockroachDB. With Langfuse keys set, each turn shows up
in Langfuse as a trace: the retriever call against CockroachDB, the model call,
the session the turns belong to, and a score.

It runs with no API keys at all, using fake models and no tracing:

    pip install langchain-cockroachdb langgraph
    python examples/langfuse_tracing.py

For real answers and real traces, add the optional packages and the keys:

    pip install langfuse langchain langchain-openai
    export OPENAI_API_KEY=...
    export LANGFUSE_PUBLIC_KEY=... LANGFUSE_SECRET_KEY=... LANGFUSE_BASE_URL=...
"""

import asyncio
import contextlib
import importlib.util
import os
import uuid
from typing import Any

from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph

from langchain_cockroachdb import (
    AsyncCockroachDBSaver,
    AsyncCockroachDBVectorStore,
    CockroachDBEngine,
)

# Replace with your connection string
CONNECTION_STRING = os.getenv(
    "COCKROACHDB_URL",
    "cockroachdb://root@localhost:26257/defaultdb?sslmode=disable",
)

TABLE_NAME = "langfuse_demo_docs"

DOCUMENTS = [
    "CockroachDB is a distributed SQL database that speaks the PostgreSQL wire protocol.",
    "By default CockroachDB keeps three replicas of every range and uses Raft consensus, "
    "so a cluster of three or more nodes can lose one without losing data.",
    "A multi-region CockroachDB database can pin each row to a home region with "
    "REGIONAL BY ROW tables, which keeps data close to the people who use it.",
    "CockroachDB stores embeddings in VECTOR columns and can index them for "
    "approximate nearest-neighbor search.",
    "CockroachDB runs transactions at serializable isolation by default. A transaction that "
    "cannot be serialized is retried, by the database when it can and by the client otherwise.",
]

QUESTIONS = [
    "What happens to my data when a CockroachDB node fails?",
    "What did I just ask you about?",
]


def tracing_enabled() -> bool:
    """Say whether traces can be sent to Langfuse, and why not if they can't."""
    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        reason = "LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are not set"
    elif importlib.util.find_spec("langfuse") is None:
        reason = "the langfuse package is not installed"
    else:
        try:
            from langfuse import get_client

            # On Python 3.10 pip installs Langfuse 4.x, whose handler needs the langchain
            # package. Its ImportError says so.
            importlib.import_module("langfuse.langchain")
            if get_client().auth_check():
                print("Langfuse tracing: on")
                return True
            reason = "Langfuse did not accept the keys"
        except ImportError as exc:
            reason = str(exc)
        except Exception as exc:
            reason = f"could not sign in to Langfuse: {type(exc).__name__}"
    print(f"Langfuse tracing: off ({reason})")
    return False


def build_models() -> tuple[Embeddings, BaseChatModel, int]:
    """Return embeddings, a chat model and the embedding size.

    OpenAI models when a working key and the package are there, fake ones otherwise.
    """
    if not os.getenv("OPENAI_API_KEY"):
        reason = "OPENAI_API_KEY is not set"
    elif importlib.util.find_spec("langchain_openai") is None:
        reason = "the langchain-openai package is not installed"
    else:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings

        embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
        try:
            # One small request, so a key that OpenAI rejects is found here and not mid-run.
            embeddings.embed_query("ping")
        except Exception as exc:
            reason = f"could not use the OpenAI key: {type(exc).__name__}"
        else:
            print("Models: OpenAI")
            return embeddings, ChatOpenAI(model="gpt-5-mini"), 1536

    print(f"Models: fake ({reason})")
    canned = "A canned answer from the fake model. The 'Models:' line above says why it was used."
    # The model name is for Langfuse, which warns when it cannot tell which model ran.
    fake_chat = FakeListChatModel(responses=[canned], metadata={"ls_model_name": "fake-chat-model"})
    return DeterministicFakeEmbedding(size=768), fake_chat, 768


def build_graph(
    retriever: BaseRetriever, model: BaseChatModel, checkpointer: BaseCheckpointSaver
) -> CompiledStateGraph:
    """One node: look up context in CockroachDB, then answer with the model."""

    async def answer(state: MessagesState, config: RunnableConfig) -> dict[str, Any]:
        # Pass config on so callbacks reach the retriever and the model. On Python 3.10
        # nested async calls do not get them otherwise.
        question = str(state["messages"][-1].content)
        docs = await retriever.ainvoke(question, config)
        context = "\n".join(doc.page_content for doc in docs)
        prompt = SystemMessage(f"Answer briefly, using this context where it helps:\n{context}")
        reply = await model.ainvoke([prompt, *state["messages"]], config)
        return {"messages": [reply]}

    graph = StateGraph(MessagesState)
    graph.add_node("answer", answer)
    graph.add_edge(START, "answer")
    return graph.compile(checkpointer=checkpointer)


async def main() -> None:
    """Run two turns of one conversation, traced when Langfuse is configured."""
    print("Tracing a CockroachDB retrieval agent with Langfuse\n")

    tracing = tracing_enabled()
    embeddings, model, vector_dim = build_models()

    print(f"\n1. Loading {len(DOCUMENTS)} documents into '{TABLE_NAME}'...")
    engine = CockroachDBEngine.from_connection_string(CONNECTION_STRING)
    await engine.ainit_vectorstore_table(
        table_name=TABLE_NAME,
        vector_dimension=vector_dim,
        drop_if_exists=True,
    )
    vectorstore = AsyncCockroachDBVectorStore(
        engine=engine,
        embeddings=embeddings,
        collection_name=TABLE_NAME,
    )
    await vectorstore.aadd_texts(DOCUMENTS)
    # The name is what the retriever span is called in a trace.
    retriever = vectorstore.as_retriever(name="CockroachDB retriever", search_kwargs={"k": 2})

    # One id names both the LangGraph thread and the Langfuse session.
    session_id = f"thread-{uuid.uuid4().hex[:8]}"
    config: RunnableConfig = {"configurable": {"thread_id": session_id}}

    handler = None
    attributes: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
    if tracing:
        from langfuse import get_client, propagate_attributes
        from langfuse.langchain import CallbackHandler

        handler = CallbackHandler()
        config["callbacks"] = [handler]
        attributes = propagate_attributes(
            user_id="demo-user",
            session_id=session_id,
            tags=["cockroachdb", "langchain"],
        )

    print(f"\n2. Asking {len(QUESTIONS)} questions in session '{session_id}'...")
    async with AsyncCockroachDBSaver.from_conn_string(CONNECTION_STRING) as saver:
        await saver.setup()
        graph = build_graph(retriever, model, saver)

        with attributes:
            for question in QUESTIONS:
                result = await graph.ainvoke({"messages": [HumanMessage(question)]}, config)
                print(f"   Q: {question}")
                print(f"   A: {result['messages'][-1].content}\n")

        state = await graph.aget_state(config)
        print(f"3. Messages restored from CockroachDB: {len(state.values['messages'])}")

    if handler is not None:
        langfuse = get_client()
        langfuse.create_score(
            trace_id=handler.last_trace_id,
            name="user-feedback",
            value=1,
            data_type="NUMERIC",
        )
        langfuse.flush()
        print("\n4. Scored the last turn. Open it in Langfuse:")
        print(f"   {langfuse.get_trace_url(trace_id=handler.last_trace_id)}")

    await engine.aclose()


if __name__ == "__main__":
    asyncio.run(main())
