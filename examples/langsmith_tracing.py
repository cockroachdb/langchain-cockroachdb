"""Trace a retrieval agent on CockroachDB with LangSmith.

A small question-answering graph that keeps both its vectors and its
conversation memory in CockroachDB. With LangSmith configured, each turn shows
up in LangSmith as a trace: the search against CockroachDB, the model call, the
thread the turns belong to, and feedback on the last turn.

It runs with no API keys at all, using fake models and no tracing:

    pip install langchain-cockroachdb langgraph
    python examples/langsmith_tracing.py

For real answers and real traces, add the optional package and the settings:

    pip install -U langchain-openai "langsmith>=0.14.9"
    export OPENAI_API_KEY=...
    export LANGSMITH_TRACING=true LANGSMITH_API_KEY=...
    export LANGSMITH_AGENT_ID=... LANGSMITH_AGENT_ENVIRONMENT=local
"""

import asyncio
import importlib.util
import os
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import langsmith as ls
from langchain_core.embeddings import DeterministicFakeEmbedding, Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tracers.langchain import wait_for_all_tracers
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

TABLE_NAME = "langsmith_demo_docs"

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

DIRECT_SEARCH_QUESTION = "Can CockroachDB search embeddings?"

# A search takes the question and the node's config, and returns the text it found.
Search = Callable[[str, RunnableConfig], Awaitable[list[str]]]


async def tracing_session() -> str | None:
    """Return the id LangSmith stores this agent environment's traces under.

    Returns None when traces cannot be sent, and says why.
    """
    agent_id = os.getenv("LANGSMITH_AGENT_ID")
    environment = os.getenv("LANGSMITH_AGENT_ENVIRONMENT")
    if os.getenv("LANGSMITH_TRACING", "").lower() != "true":
        reason = "LANGSMITH_TRACING is not true"
    elif not os.getenv("LANGSMITH_API_KEY"):
        reason = "LANGSMITH_API_KEY is not set"
    elif not (agent_id and environment):
        reason = "LANGSMITH_AGENT_ID and LANGSMITH_AGENT_ENVIRONMENT are not both set"
    elif not hasattr(ls, "agent_address"):
        reason = "sending traces to an agent needs langsmith 0.14.9 or later"
    else:
        try:
            # One small request, so a key or an agent that LangSmith does not know is
            # found here and not mid-run.
            address = ls.agent_address(agent_id, environment)
            project = await ls.Client().sessions.resolve(**address)
        except Exception as exc:
            reason = f"LangSmith did not accept the key or the agent: {type(exc).__name__}"
        else:
            print(f"LangSmith tracing: on (agent '{agent_id}', environment '{environment}')")
            return str(project.session_id)
    print(f"LangSmith tracing: off ({reason})")
    return None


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
    # The model name is what a trace shows for this model.
    fake_chat = FakeListChatModel(responses=[canned], metadata={"ls_model_name": "fake-chat-model"})
    return DeterministicFakeEmbedding(size=768), fake_chat, 768


def build_graph(
    search: Search, model: BaseChatModel, checkpointer: BaseCheckpointSaver
) -> CompiledStateGraph:
    """One node: look up context in CockroachDB with ``search``, then answer with the model."""

    async def answer(state: MessagesState, config: RunnableConfig) -> dict[str, Any]:
        # Pass config on so the trace reaches the search and the model. On Python 3.10
        # nested async calls do not get it otherwise.
        question = str(state["messages"][-1].content)
        context = "\n".join(await search(question, config))
        prompt = SystemMessage(f"Answer briefly, using this context where it helps:\n{context}")
        reply = await model.ainvoke([prompt, *state["messages"]], config)
        return {"messages": [reply]}

    graph = StateGraph(MessagesState)
    graph.add_node("answer", answer)
    graph.add_edge(START, "answer")
    return graph.compile(checkpointer=checkpointer)


async def main() -> None:
    """Run three turns of one conversation, traced when LangSmith is configured."""
    print("Tracing a CockroachDB retrieval agent with LangSmith\n")

    session_id = await tracing_session()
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
    # The name is what the retriever run is called in a trace.
    retriever = vectorstore.as_retriever(name="CockroachDB retriever", search_kwargs={"k": 2})

    async def retriever_search(question: str, config: RunnableConfig) -> list[str]:
        """Search through the retriever. LangChain traces this by itself."""
        docs = await retriever.ainvoke(question, config)
        return [doc.page_content for doc in docs]

    @ls.traceable(run_type="retriever", name="CockroachDB search with distances")
    async def scored_search(question: str, config: RunnableConfig) -> list[dict[str, Any]]:
        """Search the store directly, to get each match's distance.

        A direct call is not traced by itself, so traceable records it. LangSmith shows the
        documents when they come back in this form. The config ties the run to the node
        that called it. On Python 3.10 it would start a trace of its own otherwise.
        """
        found = await vectorstore.asimilarity_search_with_score(question, k=2)
        return [
            {"page_content": doc.page_content, "type": "Document", "metadata": {"distance": d}}
            for doc, d in found
        ]

    async def direct_search(question: str, config: RunnableConfig) -> list[str]:
        """Search the store directly, through the function traceable wraps."""
        return [doc["page_content"] for doc in await scored_search(question, config=config)]

    # LangSmith asks for UUID v7 ids. Older langsmith versions cannot make them, and
    # without tracing any id will do.
    new_id = getattr(ls, "uuid7", uuid.uuid4)
    # One id names both the LangGraph thread and the LangSmith thread.
    thread_id = str(new_id())
    run_id = new_id()

    def turn_config() -> RunnableConfig:
        """Config for one turn. Its run id becomes the id of the turn's trace."""
        nonlocal run_id
        run_id = new_id()
        return {
            "configurable": {"thread_id": thread_id},
            "run_id": run_id,
            "metadata": {"user_id": "demo-user"},
            "tags": ["cockroachdb", "langchain"],
        }

    async with AsyncCockroachDBSaver.from_conn_string(CONNECTION_STRING) as saver:
        await saver.setup()
        graph = build_graph(retriever_search, model, saver)
        direct_graph = build_graph(direct_search, model, saver)

        # Without a session nothing is sent, even if LANGSMITH_TRACING is true.
        with ls.tracing_context(enabled=session_id is not None):
            print(f"\n2. Asking {len(QUESTIONS)} questions in thread '{thread_id}'...")
            for question in QUESTIONS:
                result = await graph.ainvoke({"messages": [HumanMessage(question)]}, turn_config())
                print(f"   Q: {question}")
                print(f"   A: {result['messages'][-1].content}\n")

            print("3. Asking one more, with a direct search wrapped in traceable...")
            result = await direct_graph.ainvoke(
                {"messages": [HumanMessage(DIRECT_SEARCH_QUESTION)]}, turn_config()
            )
            print(f"   Q: {DIRECT_SEARCH_QUESTION}")
            print(f"   A: {result['messages'][-1].content}\n")

        state = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        print(f"4. Messages restored from CockroachDB: {len(state.values['messages'])}")

    if session_id is not None:
        # Traces go out in the background. Wait for them before the script ends.
        wait_for_all_tracers()
        client = ls.Client()
        client.create_feedback(
            key="user-feedback",
            score=1,
            trace_id=run_id,
            session_id=session_id,
        )
        client.flush()
        link = await client.runs.get_url(str(run_id), project_id=session_id, trace_id=str(run_id))
        print("\n5. Left feedback on the last turn. Open it in LangSmith:")
        print(f"   {link.url}")

    await engine.aclose()


if __name__ == "__main__":
    asyncio.run(main())
