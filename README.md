# <picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/cockroachdb/langchain-cockroachdb/main/assets/cockroachlabs-icon-dark-bg.svg"><img src="https://raw.githubusercontent.com/cockroachdb/langchain-cockroachdb/main/assets/cockroachlabs-icon-light-bg.svg" width="25" height="25" style="vertical-align: middle;" alt="Cockroach Labs"/></picture> langchain-cockroachdb

[![Tests](https://github.com/cockroachdb/langchain-cockroachdb/actions/workflows/test.yml/badge.svg)](https://github.com/cockroachdb/langchain-cockroachdb/actions/workflows/test.yml)
[![PyPI version](https://img.shields.io/pypi/v/langchain-cockroachdb)](https://pypi.org/project/langchain-cockroachdb/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Downloads](https://static.pepy.tech/badge/langchain-cockroachdb)](https://pepy.tech/projects/langchain-cockroachdb?timeRange=threeMonths&category=version&includeCIDownloads=true&granularity=weekly&viewType=line&versions=Total%2C0.*)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)

<p>
  <strong>LangChain integration for CockroachDB with native vector support</strong>
</p>

<p>
  <a href="#quick-start">Quick Start</a> •
  <a href="#features">Features</a> •
  <a href="https://cockroachdb.github.io/langchain-cockroachdb/">Documentation</a> •
  <a href="https://github.com/cockroachdb/langchain-cockroachdb/tree/main/examples">Examples</a> •
  <a href="#contributing">Contributing</a>
</p>

---

## Overview

Build LLM applications with **CockroachDB's distributed SQL database** and **native vector search** capabilities. This integration provides:

- 🎯 **Native Vector Support** - CockroachDB's `VECTOR` type
- 🚀 **C-SPANN Indexes** - Distributed vector indexes optimized for scale
- 🔄 **Automatic Retries** - Retries transient CockroachDB errors (40001, 40003, 08xxx, 57P01, 58C00, 58C01) on every operation
- ⚡ **Async & Sync APIs** - Choose based on your use case
- 🏗️ **Distributed by Design** - Built for CockroachDB's architecture

## Quick Start

### Installation

```bash
pip install langchain-cockroachdb
```

### Basic Usage

```python
import asyncio
from langchain_cockroachdb import AsyncCockroachDBVectorStore, CockroachDBEngine
from langchain_openai import OpenAIEmbeddings

async def main():
    # Initialize
    engine = CockroachDBEngine.from_connection_string(
        "cockroachdb://user:pass@host:26257/db"
    )
    
    await engine.ainit_vectorstore_table(
        table_name="documents",
        vector_dimension=1536,
    )
    
    vectorstore = AsyncCockroachDBVectorStore(
        engine=engine,
        embeddings=OpenAIEmbeddings(),
        collection_name="documents",
    )
    
    # Add documents
    await vectorstore.aadd_texts([
        "CockroachDB is a distributed SQL database",
        "LangChain makes building LLM apps easy",
    ])
    
    # Search
    results = await vectorstore.asimilarity_search(
        "Tell me about databases",
        k=2
    )
    
    for doc in results:
        print(doc.page_content)
    
    await engine.aclose()

asyncio.run(main())
```

### Long-Term Memory for LangGraph

`CockroachDBStore` gives LangGraph agents memory that every thread can read, with semantic search and expiry:

```python
from langchain_cockroachdb import CockroachDBStore
from langchain_openai import OpenAIEmbeddings

with CockroachDBStore.from_conn_string(
    "cockroachdb://user:pass@host:26257/db",
    pool_config={"max_size": 10},
    index={"dims": 1536, "embed": OpenAIEmbeddings(model="text-embedding-3-small")},
    ttl={"default_ttl": 60 * 24 * 30},  # minutes
) as store:
    store.setup()
    store.put(("user", "alice", "memories"), "seat", {"text": "Prefers window seats"})
    results = store.search(("user", "alice"), query="Where does Alice like to sit?")
    # Pass store=store to create_agent, StateGraph.compile or create_deep_agent
```

See the [Long-Term Memory guide](https://cockroachdb.github.io/langchain-cockroachdb/guides/long-term-memory/).

## Features

### Vector Store
- Native `VECTOR` type support with C-SPANN indexes
- Advanced metadata filtering (`$and`, `$or`, `$gt`, `$in`, etc.)
- Hybrid search (full-text + vector similarity)
- Multi-tenancy with namespace-based isolation and C-SPANN prefix columns

### Chat History
- Persistent conversation storage in CockroachDB
- Session management by thread ID
- Drop-in replacement for other LangChain chat history implementations

### LangGraph Checkpointer
- Short-term memory for multi-turn LangGraph agents
- Human-in-the-loop with interrupt/resume support
- Both `CockroachDBSaver` (sync) and `AsyncCockroachDBSaver`
- Compatible with LangGraph's `compile(checkpointer=...)` interface

### LangGraph Long-Term Memory Store
- Memory that every thread can read, for LangGraph agents and Deep Agents
- Both `CockroachDBStore` (sync) and `AsyncCockroachDBStore`, with the API of LangGraph's `PostgresStore`
- Semantic search on a C-SPANN vector index, with metadata filters
- Expiry through CockroachDB row-level TTL, with no sweeper thread
- `delete_namespace` deletes a user's memories in one transaction
- Keeping memories true: `reconcile` settles a new memory against the ones it may conflict with in one serializable transaction, or `find_conflicts` and `resolve` let an LLM or a person decide, with opt-in version history, provenance, `confirm` and conditional writes

### Reliability and Retries
- Retries transient CockroachDB errors (40001, 40003, 08xxx, 57P01, 58C00, 58C01, 53300) on every operation
- Configurable `RetryPolicy` with exponential backoff, jitter and optional hang guards
- Idempotent writes (UPSERTs, ON CONFLICT DO NOTHING) for safe retries
- Connection pooling with health checks and pre-ping
- Works with both SERIALIZABLE (default, recommended) and READ COMMITTED isolation
- See the [Retries and Resilience guide](https://cockroachdb.github.io/langchain-cockroachdb/guides/resilience/)

### Tracing
- Works with LangSmith and Langfuse, with no change to the library
- One trace per turn: the search against CockroachDB, the model call and what it cost
- A conversation's turns are grouped under the thread id the checkpointer uses
- See the [Tracing with LangSmith](https://cockroachdb.github.io/langchain-cockroachdb/guides/langsmith/) and [Tracing with Langfuse](https://cockroachdb.github.io/langchain-cockroachdb/guides/langfuse/) guides

### Developer Experience
- Async-first design for high concurrency
- Sync wrapper for simple scripts
- Type-safe with full type hints
- Unit tests, plus integration and end to end tests against real CockroachDB (v25.4 LTS and v26.4)

## Documentation

**📚 [Complete Documentation](https://cockroachdb.github.io/langchain-cockroachdb/)**

**LangChain Official Integration Docs:**
- [CockroachDB Provider](https://docs.langchain.com/oss/python/integrations/providers/cockroachdb)
- [CockroachDB Vector Store](https://docs.langchain.com/oss/python/integrations/vectorstores/cockroachdb)
- [CockroachDB Chat Message History](https://docs.langchain.com/oss/python/integrations/chat_message_histories/cockroachdb)

**Getting Started:**
- [Installation](https://cockroachdb.github.io/langchain-cockroachdb/getting-started/installation/)
- [Quick Start](https://cockroachdb.github.io/langchain-cockroachdb/getting-started/quick-start/)
- [Configuration](https://cockroachdb.github.io/langchain-cockroachdb/getting-started/configuration/)

**Guides:**
- [Vector Store](https://cockroachdb.github.io/langchain-cockroachdb/guides/vector-store/)
- [Vector Indexes](https://cockroachdb.github.io/langchain-cockroachdb/guides/vector-indexes/)
- [Hybrid Search](https://cockroachdb.github.io/langchain-cockroachdb/guides/hybrid-search/)
- [Chat History](https://cockroachdb.github.io/langchain-cockroachdb/guides/chat-history/)
- [Multi-Tenancy](https://cockroachdb.github.io/langchain-cockroachdb/guides/multi-tenancy/)
- [LangGraph Checkpointer](https://cockroachdb.github.io/langchain-cockroachdb/guides/checkpointer/)
- [LangGraph Long-Term Memory](https://cockroachdb.github.io/langchain-cockroachdb/guides/long-term-memory/)
- [Async vs Sync](https://cockroachdb.github.io/langchain-cockroachdb/guides/async-vs-sync/)
- [Retries and Resilience](https://cockroachdb.github.io/langchain-cockroachdb/guides/resilience/)
- [Tracing with Langfuse](https://cockroachdb.github.io/langchain-cockroachdb/guides/langfuse/)
- [Tracing with LangSmith](https://cockroachdb.github.io/langchain-cockroachdb/guides/langsmith/)

## Examples

**🔧 [Working Examples](https://github.com/cockroachdb/langchain-cockroachdb/tree/main/examples)**

- [`quickstart.py`](https://github.com/cockroachdb/langchain-cockroachdb/blob/main/examples/quickstart.py) - Get started in 5 minutes
- [`sync_usage.py`](https://github.com/cockroachdb/langchain-cockroachdb/blob/main/examples/sync_usage.py) - Synchronous API
- [`vector_indexes.py`](https://github.com/cockroachdb/langchain-cockroachdb/blob/main/examples/vector_indexes.py) - Index optimization
- [`hybrid_search.py`](https://github.com/cockroachdb/langchain-cockroachdb/blob/main/examples/hybrid_search.py) - FTS + vector search
- [`metadata_filtering.py`](https://github.com/cockroachdb/langchain-cockroachdb/blob/main/examples/metadata_filtering.py) - Advanced queries
- [`chat_history.py`](https://github.com/cockroachdb/langchain-cockroachdb/blob/main/examples/chat_history.py) - Persistent conversations
- [`checkpointer.py`](https://github.com/cockroachdb/langchain-cockroachdb/blob/main/examples/checkpointer.py) - LangGraph checkpointer
- [`long_term_memory.py`](https://github.com/cockroachdb/langchain-cockroachdb/blob/main/examples/long_term_memory.py) - LangGraph long-term memory store
- [`memory_reconciliation.py`](https://github.com/cockroachdb/langchain-cockroachdb/blob/main/examples/memory_reconciliation.py) - Keeping memories true: reconcile, history, confirm and conditional writes
- [`multi_tenancy.py`](https://github.com/cockroachdb/langchain-cockroachdb/blob/main/examples/multi_tenancy.py) - Namespace-based multi-tenancy
- [`retry_configuration.py`](https://github.com/cockroachdb/langchain-cockroachdb/blob/main/examples/retry_configuration.py) - Configuration patterns
- [`resilience.py`](https://github.com/cockroachdb/langchain-cockroachdb/blob/main/examples/resilience.py) - Real CockroachDB errors injected while the library retries
- [`langfuse_tracing.py`](https://github.com/cockroachdb/langchain-cockroachdb/blob/main/examples/langfuse_tracing.py) - A retrieval agent traced with Langfuse
- [`langsmith_tracing.py`](https://github.com/cockroachdb/langchain-cockroachdb/blob/main/examples/langsmith_tracing.py) - A retrieval agent traced with LangSmith

## Development

### Setup

```bash
# Clone repository
git clone https://github.com/cockroachdb/langchain-cockroachdb.git
cd langchain-cockroachdb

# Install dependencies
pip install -e ".[dev]"

# Start CockroachDB
docker-compose up -d

# Run tests
make test
```

### Documentation

```bash
# Install docs dependencies
pip install -e ".[docs]"

# Serve documentation locally
mkdocs serve

# Open http://127.0.0.1:8000
```

### Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](https://github.com/cockroachdb/langchain-cockroachdb/blob/main/CONTRIBUTING.md) for guidelines.

## Why CockroachDB?

- **Distributed SQL** - Scale horizontally across regions
- **Native Vector Support** - First-class `VECTOR` type and C-SPANN indexes  
- **Strong Consistency** - SERIALIZABLE isolation by default, READ COMMITTED also supported
- **Cloud Native** - Deploy anywhere (IBM, AWS, GCP, Azure, on-prem)
- **PostgreSQL Compatible** - Familiar SQL with distributed superpowers

## Links

- [GitHub Repository](https://github.com/cockroachdb/langchain-cockroachdb)
- [PyPI Package](https://pypi.org/project/langchain-cockroachdb/)
- [CockroachDB Documentation](https://www.cockroachlabs.com/docs/)
- [LangChain Documentation](https://python.langchain.com/)
- [Report Issues](https://github.com/cockroachdb/langchain-cockroachdb/issues)

## License

Apache License 2.0 - see [LICENSE](https://github.com/cockroachdb/langchain-cockroachdb/blob/main/LICENSE) for details.

## Acknowledgments

Built for the CockroachDB and LangChain communities.

- [CockroachDB](https://www.cockroachlabs.com/) - Distributed SQL database
- [LangChain](https://github.com/langchain-ai/langchain) - LLM application framework
