# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- A "Tracing with Langfuse" guide and `examples/langfuse_tracing.py`: a LangGraph agent with its vector search and its checkpointer on CockroachDB, traced with [Langfuse](https://langfuse.com). Each turn is a trace with the retriever call, the model call and its cost. The turns are grouped into a session and the last one is scored. The guide has screenshots of a trace, a session and a scored trace. The example runs without API keys, on fake models and with tracing off. Docs and example only; the library is unchanged.
- A "Tracing with LangSmith" guide and `examples/langsmith_tracing.py`: the same LangGraph agent, traced with [LangSmith](https://smith.langchain.com). Tracing is switched on with environment variables, with no callback handler. Each turn is a trace with the retriever call, the model call and its cost. LangGraph's `thread_id` is also what LangSmith groups traces by, so the turns saved in CockroachDB show as one thread. The guide also covers feedback, tracing a direct `asimilarity_search_with_score()` call with `traceable`, and keeping inputs and outputs out of the traces, with screenshots of a thread, the trace list and the agent's overview. The example runs without API keys, on fake models and with tracing off. Docs and example only; the library is unchanged.

### Changed

- Tested on CockroachDB v26.4. CI's main jobs now run on v26.4.1, next to the v25.4 minimum. On v26.4 a vector index that sets `min_partition_size` must set `max_partition_size` too, at least four times it: v26.4 enforces that ratio and rejects a minimum given alone (cockroachlabs/cockroach#13982). Earlier versions accept a minimum on its own. The vector index guide and the `CSPANNIndex` docstring now say so. The memory store's `cspann` setting already required both sizes.

### Fixed

- The logo in the docs header, the favicon and the README showed at about half size, because the image files were about twice as wide as the mark drawn in them. The files are now cropped to the mark.

## [0.6.0] - 2026-11-10

### Added

- Memory reconciliation on `CockroachDBStore` and `AsyncCockroachDBStore`, to keep long-term memory true. `reconcile(namespace, key, value, policy=...)` writes a memory and, in one serializable transaction, finds the memories it may conflict with, runs the application's policy on them, and supersedes, deletes, confirms or keeps each one. The candidates are the live memory under the same key, the memories whose value holds the same `slot` value, and on a store with an index those whose vectors score at or above `threshold`. That is 0.8 by default on a cosine store, and must be given on an `l2` or `inner_product` store. The candidates are read in the transaction that writes, so two agents that reconcile contradictory memories for one user cannot both win. `find_conflicts` and `resolve` do the same in two steps, so an LLM or a person can decide while no transaction is open. `resolve` checks that the memories the decision depends on still have the version and `updated_at` that `find_conflicts` read. If one changed, it raises `ConflictsChanged` and writes nothing. The built-in policies are `supersede_same_slot()`, `skip_duplicates()`, `supersede_similar()`, `keep_all()` and `first_of()`, and `reconcile` has no default policy. `skip_duplicates()` skips a new memory that repeats one already stored, and confirms that memory. With a `slot`, only a memory in the same slot counts as a repeat, so a repeat outside the slot never keeps an older memory in the slot live. For a key that holds a live memory, it skips only a save of the same value, and never an update to another value, which `first_of` passes to the next policy. The store setting `reconcile_scan_limit` (default 2000) is the most vectors a namespace may hold for its similar candidates to be ranked exactly. A larger namespace takes them from the C-SPANN index.
- Version history, turned on with `history=True` or `history={"ttl_days": ...}` on the store and on `from_conn_string`. `setup()` then creates `<table>_history`. Every write that overwrites, supersedes or deletes a memory keeps the version it ends, in the same transaction, with when its fact was true, why it ended, what replaced it and its provenance. That includes plain `put` and `delete`, so LangMem-style tools, which write through them, get history too. With history on, `delete` is a soft delete. `purge(namespace, key)` removes a memory with its vectors and its history, `delete_namespace` removes the history under the prefix too, even on a store created without history when the history table exists, and `history(namespace, key)` lists a memory's old versions. Without a key, `history(namespace)` lists the old versions of every memory in the namespace, newest first, each with its key and `superseded_by`, so the old versions of memories saved under generated keys can be found too. `limit` and `offset` page through both forms.
- Provenance and valid time. `reconcile`, `find_conflicts` and `put_if` take `provenance`, any JSON object, kept in its own column, and `valid_at`, when the fact became true. Without `valid_at` the valid time comes from the database's clock. Of the built-in policies, only `supersede_same_slot()` and `supersede_similar()` compare valid times: a fact that arrives late is recorded as superseded instead of replacing a newer one, and a late fact under its own live key is skipped, not recorded. `record(namespace, key)` returns a live memory with its version, provenance, valid time and confirmations.
- `confirm(namespace, key, ttl=...)` marks a memory as confirmed. It renews the expiry, from the memory's own TTL or from minutes, None or a function of the memory, and counts the confirmation. Confirmations belong to the fact: a write that changes the value starts them again from none, an exact re-save keeps them, and history keeps each version's count. `record` and `find_conflicts` never push back an expiry, and with `refresh_on_read=False` expiry follows confirmations rather than reads.
- Conditional writes. `put_if(namespace, key, value, expected=record)` and `delete_if(namespace, key, expected=record)` apply only if the memory is still the one `record` returned, and `expected=None` creates a memory only if none is live under the key. A conflict is returned, not raised: the `ConditionalWrite` result has `applied=False` and `current`, the live memory, to merge with.
- The async store has each of these methods as a coroutine with an `a` prefix. The new types and policies are exported from `langchain_cockroachdb.store`: `Proposal`, `Candidate`, `Decision`, `Action`, `Conflicts`, `ConflictsChanged`, `ReconcileResult`, `MemoryRecord`, `MemoryVersion`, `ConditionalWrite`, `HistoryConfig`, `Policy` and `validate_decision`. `RECONCILE_SERDE_TYPES`, exported there too, lists the classes these values hold, in the form that a checkpoint serializer's `allowed_msgpack_modules` takes from langgraph-checkpoint 4.0.1. With it, a `Conflicts` or a `Decision` can wait in graph state while a person decides.
- What this does not do: the store makes no LLM calls, though a judge in the two-step flow may. It does not record TTL expiry in history either, since CockroachDB's TTL job deletes rows directly. A changefeed on the items table captures those deletes.
- `examples/memory_reconciliation.py`, and a "Keeping memories true" section in the long-term memory guide, with an example page and API entries in the documentation.
- A guide to virtual-cluster connections for the engine, chat history, the checkpointers and the store: a Cockroach Continuum virtual cluster's own connection string, or a self-hosted virtualized cluster selected with the percent-encoded `options=-ccluster%3D<name>`. Unit tests cover connection-string handling, and an opt-in suite checks that two virtual clusters keep their data apart.
- Recovery tests for LangGraph graphs on pooled checkpointers: an application process that is killed and restarted in a fresh process, and a pooled connection lost while a graph runs. Graphs resume from their last saved checkpoint, a node that finished and saved its writes does not run again, and no checkpoint write is lost or duplicated.
- A checkpointer guide section on LangGraph's durability modes. It explains that LangGraph's default, `"async"`, can lose the last checkpoint and the tool call recorded in it when the process dies, why an idempotency key built from the tool-call ID does not catch the repeat that follows, and when to pass `durability="sync"`.

### Changed

- Upgrading from 0.5: run `setup()` once. It applies migration 2, which adds `version`, `provenance`, `confirmed_at`, `confirmations`, `write_id`, `valid_at` and `confirm_id` to the items table in one statement. On a large table, run it once from a single process before the rollout: the backfill takes longer the more items the table holds. When several processes run `setup()` at once, the statement from all but one returns at once, before the columns exist, so each of those waits until the columns are public and SHOW JOBS shows no schema change job on the table, for up to `SCHEMA_CHANGE_SETTLE_SECONDS` (10 minutes, exported), before it records migration 2. A store that finds migration 2 recorded then never writes columns that are not there yet. Two cases leave the columns alone to decide: SHOW JOBS shows a role without admin only its own jobs, and it can cut a long qualified table name from a job's description. If no job applies the migration, as after a peer's migration failed, the waiting `setup()` applies it itself and logs that at INFO. The wait logs an INFO line when it starts, a WARNING once it has waited `SCHEMA_CHANGE_QUIET_SECONDS` (30) and one a minute after that, and an INFO line when it ends. If it runs out, `setup()` raises `TimeoutError` saying what remained. The wait is not a retry, so `max_attempts=1` does not shorten it. Until then the store works as 0.5 did, and the new methods raise `ValueError` asking for `setup()`. With history off and the new methods unused, the store behaves as in 0.5 apart from the new columns. During a rolling upgrade, 0.5 writers do not bump the version but do set `updated_at`, and `resolve`, `put_if` and `delete_if` check both. 0.5 writers never archive, and one that re-creates a deleted key starts it again at version 1, which history then cannot keep, since it already holds a version 1 of that key. So turn history on only once every writer runs 0.6.0. On the checkpointers, if you turned on row-level TTL, run `enable_ttl()` once more with the same interval and cron (see Fixed). That adds the grace for blob rows, stores months and years as days, and brings forward the blob rows of threads idle since the upgrade, pausing TTL while it does. It blocks for about 15 seconds plus the pass, so if startup probes are tight, run it once from a single process or a one-off job before the rollout. Until then, puts refresh blob rows, but a thread that has written since the upgrade can lose blob rows up to a tenth of the interval before its last checkpoint expires, a thread idle since the upgrade up to the whole interval before, and a setting in months or years is refreshed only approximately.
- Least-privilege roles. An application role that did not run `setup()` needs SELECT, INSERT, UPDATE and DELETE on the items and vectors tables, and on the history table when history is on. With history off, it still needs SELECT and DELETE on a history table left from when history was on, since `delete_namespace` deletes the namespace's rows there, and fails as a whole without them. The store now reads the migrations table before its first write, to learn whether migration 2 is in place. A role without SELECT on it, or a store whose tables were created without `setup()` and have no migrations table, reads the items table's columns instead. On a multi-node cluster such a role can fail one write in the seconds after `setup()` applies migration 2, so run `setup()` before rolling out 0.6.0, or grant SELECT on the migrations table. Without that grant, the first store call inside a transaction the caller opened gets the permission error, once per store. Only the grant avoids it.
- A memory store semantic search takes at least 41 vectors from the C-SPANN index for its window, where it took twice the page. Finding 41 costs the index about the same as finding fewer: on a 20,000-row table it read about 10% more rows than a window of 9, in the same time. A larger window lets more filtered searches skip the exact second query.
- The README and the docs site use the new Cockroach Labs logo, and the docs site has a favicon that follows the system theme.

### Fixed

- A vector store search with a metadata `filter` now uses the C-SPANN index. CockroachDB uses a vector index only when every filter matches its prefix columns, so a filter made every filtered `similarity_search` and its variants, every filtered MMR search and the vector leg of every filtered hybrid search scan the table. With a usable index, the store now takes the nearest rows from the index (twice `k` plus one, and at least 41), applies the filter to them, and runs the exact search as before when fewer than `k` rows pass: always when none does, and when some do unless the window held every row of the table or namespace. The exact search returns only the store's namespace, but its plan can scan the whole table. A result that comes from the window is approximate, as every index search is, and the beam size sets how close it comes; filtered searches used to scan and were exact. In MMR search `fetch_k` takes the place of `k`, and in hybrid search so does its pool, `fetch_k` or `max(4 * k, 20)`. A usable index is on the embedding column, has the operator class of the store's distance strategy, and has no prefix column for a store without a namespace, or the namespace column as its only prefix column for a namespaced store. A namespaced store also needs the primary key or an index to lead with the namespace column, as `ainit_vectorstore_table` creates, or it keeps the exact search. The store reads the table's indexes with `SHOW CREATE TABLE` on its first filtered search. The engine keeps the answer for every store on it with the same table, embedding column, distance strategy and namespace column, so a store built per request does not read again. It reads again once `VECTOR_INDEX_REFRESH_SECONDS` (60, exported) have passed, and right after an index is applied or dropped through any store on the engine. If that read fails with a database error that the retry policy does not retry, such as a missing privilege, the store logs it once at INFO and runs the exact search. Without a filter or a usable index, a search runs the same single statement as before. The vector indexes guide has a new section on filtered search. It now gives the default beam size as 32, says that prefix columns come only from `prefix_columns` and that a key in `filter` is never one, and warns that building an index on a table that holds data blocks writes to it until the backfill ends.
- `setup()` run by several processes at once now converges, as when pods restart into 0.6.0 together. On CockroachDB v25.4 a TTL change fails while another schema change runs on the same table. While one process's migration 2 backfills the items table, which takes longer the more items it holds, the others go on to change its TTL settings. That error was retried under the store's retry policy, for about a second by default, so their `setup()` could fail. `setup()` now reads each table's TTL settings first and changes them only when they differ, so the processes after the first change nothing. And the error now has a retry budget sized for schema changes: each TTL change retries it for up to ten minutes of wall time by default, as long as a `setup()` waits for another process's migration, so it also waits out a long backfill or vector index build. A `setup()` can wait one such budget per table whose TTL it changes. It logs a WARNING on the first retry and at most one a minute after that. The same budget applies to the store's `disable_ttl()` and `adisable_ttl()`, and to `enable_ttl()` and `disable_ttl()` on the checkpointers and their async forms. Its defaults are exported as `SCHEMA_CHANGE_BUSY_SECONDS` (600) and `SCHEMA_CHANGE_BUSY_MAX_BACKOFF` (3 seconds), and `schema_change_policy()` takes `seconds` and `max_backoff` and keeps a `RetryPolicy` subclass's `is_retryable` and `delay` overrides for every other error. Other errors keep the policy's own attempts and backoff, and `max_attempts=1` still turns every retry off.
- Loading the state of a graph that uses LangGraph's `DeltaChannel` read the checkpoint history one checkpoint at a time. Deep Agents stores its messages and files in delta channels, which keep only each step's change and a full snapshot every 50 updates, so LangGraph asks the checkpointer for the history back to the last snapshot on every `get_state` and every resumed run. The checkpointers inherited LangGraph's default for that request, which calls `get_tuple` once per ancestor, three queries each. Loading a Deep Agent's state after four turns took 63 queries, and the count grew with every turn until the next snapshot. `CockroachDBSaver` and `AsyncCockroachDBSaver` now override `get_delta_channel_history` and `aget_delta_channel_history`. They follow the parent chain with a recursive query and load each page of ancestors in one batch, in pages that start at 16 ancestors and grow up to 256 (`DELTA_HISTORY_FIRST_PAGE`, `DELTA_HISTORY_PAGE_SIZE`). The result is the same as LangGraph's default, which the new tests check on every checkpoint of real graphs, including a forked thread.
- A checkpoint's pending writes came back ordered by `task_id`, a hash, instead of LangGraph's `writes_sort_key` order (`task_path`, `task_id`, `idx`). LangGraph replays stored writes in the order the checkpointer returns them, so when parallel tasks in one step wrote the same channel, state rebuilt after a reload could differ from the state the run produced. With a `DeltaChannel`, such as Deep Agents' messages and files, a reloaded list could come back in a different order. `get_tuple`, `list` and their async versions now return pending writes in `writes_sort_key` order.
- Row-level TTL on the checkpointers could delete values that an active thread still used. `enable_ttl()` expires each row by its own `created_at`. A blob row holds one channel version and is written once, so a channel that had not changed since an early step, such as a profile set on the first turn, kept its first blob row, which every newer checkpoint used. Once that row was older than the interval, the TTL job deleted it, and the value dropped out of the thread's state without an error. On an idle thread, blob rows could also expire before the checkpoint that used them. With TTL on, `put` and `aput` now bring `created_at` forward on the blob rows the new checkpoint uses but does not write, once they are older than a tenth of the interval (`TTL_REFRESH_FRACTION`, 10), in the same transaction as the checkpoint. `enable_ttl()` gives blob rows that tenth as a grace, `(created_at + interval + interval / 10)`, keeps checkpoints and writes at `(created_at + interval)`, stores months and years as days, 30 to a month and 365 to a year, since calendar months differ in length and no grace could cover them, and refuses an interval longer than 106,751 days, the longest duration CockroachDB keeps. When it turns TTL on or changes it, it first writes the new settings with TTL paused (`ttl_pause`), so nothing is deleted, and waits `TTL_STATE_CACHE_SECONDS` (10) plus `TTL_PAUSE_MARGIN_SECONDS` (5), or plus the retry policy's `attempt_timeout` when that is longer, so that every saver reads the new setting and the puts already under way finish; savers refresh while TTL is paused. Then it makes one pass, so threads idle at that moment are covered too: each blob row that checkpoints inside the interval use, and that is older than the newest of them by more than the window, is brought forward to now. Only rows left unchanged that long are rewritten, not the table. The pass reads every checkpoint once, `TTL_REFRESH_BATCH_SIZE` (500) at a time, changes at most `TTL_REFRESH_UPDATE_SIZE` (100) rows per `UPDATE`, each its own short statement under the retry policy's `ddl_attempt_timeout`, and logs at INFO when it starts and ends. Then it reads the setting again and resumes TTL, `checkpoint_blobs` last, unless another run has written a different setting meanwhile: it leaves the resume to that run and logs at INFO. CockroachDB may skip its next scheduled TTL job once after the resume, with "found a recent schema change", which delays deletion by one cron period. So whenever the setting changes, `enable_ttl()` blocks for about 15 seconds on a table of any size, plus the pass, the first call after upgrading included, and it returns at once when the same setting is in place and running; any other change makes the whole run, a longer interval too. A run that stops before it resumes TTL leaves it paused, which deletes nothing. One that stops during the resume leaves only `checkpoint_blobs` paused, so checkpoints and writes expire again while blob rows stay, which only leaves behind blob rows that no checkpoint uses. The next `enable_ttl()` finishes either, and a saver that finds TTL paused logs a WARNING once per process each time, saying to run `enable_ttl()` again if no run is under way. `disable_ttl()` and then `enable_ttl()` force a pass. If startup probes are tight, run `enable_ttl()` once from a single process or a one-off job before a rollout. Use one interval in every process, and change it from one process. So once `enable_ttl()` has run, a blob row expires no earlier than the newest checkpoint that uses it, and a thread expires once it has been idle for the interval. The savers read the TTL setting of `checkpoint_blobs` from the catalog on the first put that needs it, and again after `TTL_STATE_CACHE_SECONDS` (10) or right after their own `enable_ttl()` or `disable_ttl()`. Each attempt of a put decides again whether to refresh, so a retry made after the saver learns that TTL is on refreshes too. A TTL setting that `enable_ttl()` did not write turns the refresh off and is logged at INFO once per process. If that read fails with a database error that the retry policy does not retry, such as a missing privilege, puts go on without the refresh, and the saver logs a WARNING once. While TTL is on, a put that uses blob rows it does not write sends one more `UPDATE` in its transaction, and a blob row is rewritten at most once per tenth of the interval. Graphs that use `DeltaChannel` rebuild state from older checkpoints, which TTL still expires by age, so `get_delta_channel_history` now logs a WARNING, once per missing checkpoint and saver, when that history stops at a missing checkpoint before a snapshot. The checkpointer guide's TTL section says what TTL expires and covers both cases.

## [0.5.1] - 2026-10-28

### Fixed

- A checkpointer or store could fail with `prepared statement "_pg3_N" does not exist` (SQLSTATE 26000) after a batch failed before its statements ran, even when the error that failed the batch was retryable. psycopg prepares a statement on its sixth run on a connection (`prepare_threshold=5`, the default), and in pipeline mode it records the statement as prepared before the server confirms it. When an earlier statement in the batch failed, such as BEGIN refused by CockroachDB's license limit, the server never prepared it, but psycopg kept using it. A checkpoint write then failed on its retry. A store read failed on that connection every time until the connection closed, so a pool could hand out the broken connection until it was replaced, by default within an hour. Statements sent in a pipeline are no longer prepared. Statements outside a pipeline, such as the checkpointers' reads on a pool or on a connection without `pipeline=True`, still are, and every connection keeps its own `prepare_threshold`.
- `examples/long_term_memory.py` and the store guide no longer print pydantic serializer warnings. Their tools now annotate the runtime as `ToolRuntime[Context, dict]`. A plain `ToolRuntime` expects no context, and `ToolRuntime[Context]` fails on Python 3.10, which cannot fill in the default of the second type argument.
- The checkpointer guide said PostgresSaver's `prepare_threshold=0` turns prepared statements off. It prepares every query from its first run.

## [0.5.0] - 2026-10-26

### Added

- `CockroachDBStore` and `AsyncCockroachDBStore`, LangGraph long-term memory stores on CockroachDB. They implement LangGraph's `BaseStore` with the API of langgraph-checkpoint-postgres's `PostgresStore` (`from_conn_string` with `pipeline` and `pool_config`, `setup()`, `index` and `ttl`), so they work with `create_agent(store=...)`, `StateGraph.compile(store=...)` and Deep Agents' `StoreBackend`. `from_conn_string` also takes `retry_policy`, `connect_timeout`, `prepare_threshold` and `connect_kwargs`, as the checkpointers do. The two stores, `CockroachDBIndexConfig`, `CockroachDBTTLConfig` and `PoolConfig` are exported from `langchain_cockroachdb.store`, and all of them but `PoolConfig` from `langchain_cockroachdb` too.
- Semantic search on CockroachDB's `VECTOR` type, with a C-SPANN index that has the namespace as a prefix column. `index` takes LangGraph's `dims`, `embed` and `fields`, plus `distance_type` (`cosine`, `l2` or `inner_product`), `cspann` partition sizes, `flat` to skip the index, and `beam_size`, which is set for each search. A search under a namespace first lists the namespaces at or under it, then ranks with the index within them, and runs a second, exact query when a filter or expired items leave its page short, unless a count shows that the index returned every vector of those namespaces. A search of the whole store, every search of a `flat` store, and a search over more than 1000 namespaces (`MAX_SEARCH_NAMESPACES`) rank every match exactly instead. So a filter or expired items never leave a page short while more matches exist.
- Expiry through CockroachDB row-level TTL. With a `ttl` configuration, `setup()` turns on the TTL job for the items and vectors tables, on a schedule from `sweep_interval_minutes` or `ttl_job_cron` (`@hourly` by default), so no sweeper thread is needed. Vectors carry their item's expiry. Expired items are left out of reads, searches and listings by default, even by a store built without `ttl`; `ttl={"omit_expired": False}` turns that off. With `refresh_on_read`, a read pushes back the expiry of the items it returns, in the same statement. `sweep_ttl()`, `start_ttl_sweeper()` and `stop_ttl_sweeper()` work as in PostgresStore. A store built without `ttl` applies no default expiry, never refreshes one, and its `setup()` leaves an existing TTL setting alone. On CockroachDB v25.4, `disable_ttl()`, `adisable_ttl()` and the TTL step of `setup()` retry while another process changes the same table.
- `delete_namespace(namespace_prefix)` and `adelete_namespace`, which delete every item and vector in a namespace and its descendants in one transaction and return the number of items deleted.
- The sync methods of `AsyncCockroachDBStore` (`batch`, `get`, `put`, `search`, `delete` and `list_namespaces`) raise `RuntimeError` instead of hanging when the store's event loop is closed or not running, or when called from a forked child, as those of `AsyncCockroachDBSaver` do. From the loop's own thread they raise `asyncio.InvalidStateError`.
- Differences from PostgresStore: the puts and deletes of one batch commit in one transaction; every call retries transient errors under the store's `RetryPolicy`; a `CockroachDBStore` on a pool runs batches concurrently; putting an item again or deleting it removes its old vectors; a filter that compares with a number matches numeric values only (PostgresStore compares text), nested dictionaries match nested keys, and `$ne` matches items without the key; results with the same score or `updated_at` are ordered by namespace and key, so paging is stable; `table_name` and `schema` configure the tables (defaults `store`, `store_vectors` and `store_migrations` in `public`); a `query` on a store without `index` logs a WARNING and runs a plain search; after `setup()`, a changed `dims` or `distance_type` raises, and other partition sizes, or `flat` with an index present, log a WARNING; `disable_ttl()` and `adisable_ttl()` remove the table TTL setting, and `drop_vector_index()` and `adrop_vector_index()` drop the vector index so that `setup()` can build it again, for example with another distance; and there is no `deserializer=` argument, because psycopg decodes JSONB before the store sees it.
- `examples/long_term_memory.py`, a LangGraph agent that saves a memory in one thread and recalls it in another, and a guide, an example page and an API page for the store in the documentation.

### Fixed

- `enable_ttl` and `disable_ttl` (and `aenable_ttl` and `adisable_ttl`) on the checkpointers no longer fail when several processes run them at once on CockroachDB v25.4. That version refuses to change a table's TTL settings while another schema change on it runs, with SQLSTATE 0A000, which was not retried. These TTL changes now retry that error under the saver's retry policy, even if its `retry_on` would refuse it; `max_attempts=1` turns this off. The code and phrase are exported as `SCHEMA_CHANGE_BUSY_SQLSTATE` and `SCHEMA_CHANGE_BUSY_MESSAGES`, with `is_schema_change_busy()` and `schema_change_policy()`.
- A checkpointer or store on one connection in pipeline mode (`pipe=`, or `from_conn_string(..., pipeline=True)`) could hang when a large write met a slow link, such as TLS to a distant cluster. psycopg's pipeline sync can leave the last bytes of a write unsent, so the server waited for them while the client waited for the server. The library now sends them before it waits. `CockroachDBSaver` and `AsyncCockroachDBSaver` had this since 0.2.0; `CockroachDBStore` and `AsyncCockroachDBStore` have the fix from the start. Pools, and single connections without a pipeline, were not affected.

## [0.4.1] - 2026-10-16

### Performance

- Checkpointers on a psycopg_pool pool now run operations concurrently, each on its own pooled connection, so one saver can serve many agents, threads or tasks. Before, every operation in the process waited on one lock, which on a multi-region cluster capped a saver at a few operations per second. A saver on a single connection (including `pipeline=True`) still runs one operation at a time. Concurrency is bounded by the pool's `max_size`; when every connection is busy, operations wait for the pool (30 s by default) and a `PoolTimeout` is not retried. On a 9-node, 3-region CockroachDB cluster (Docker, with simulated cross-region latency and a stubbed model) with 16 LangGraph agents sharing one pooled saver, throughput went from 0.27 turns per second (median turn 55 s) in 0.4.0 to about 7.5 turns per second (median turn about 1.2 s) in 0.4.1.

### Fixed

- `put` with channel blobs, `put_writes` with several writes, and `delete_thread` now send BEGIN, their statements and COMMIT as one batch, so each write is saved completely or not at all, even when the caller is cancelled or fails partway. Before, an interrupted write could leave blob rows without their checkpoint, part of a task's pending writes (which LangGraph treats as a finished task), or a half-deleted thread. A write still takes one round trip, and CockroachDB can still retry it on the server. Single-statement writes are unchanged. Connections not in autocommit mode use psycopg's `conn.transaction()` (the docs already require `autocommit=True`).
- On a single connection that the caller also uses, a write made inside a transaction the caller opened joins it as a savepoint, so the caller's commit or rollback decides. The saver never rolls back a transaction it did not open, and an error inside the caller's transaction is raised at once, without retries, so the caller's own retry loop can restart the whole transaction.
- Pooled checkpointers retry when psycopg reports the connection broken, even when the error text is unfamiliar. This fixed checkpointer retries over TLS: on CockroachDB Cloud a dropped connection reads "SSL error: unexpected eof while reading" (OpenSSL 3), which was not recognized, so a pooled saver gave up instead of retrying. That wording is now also in `TRANSIENT_MESSAGES`. A definite SQLSTATE still decides first, as on the SQLAlchemy path.
- `AsyncCockroachDBSaver`'s sync methods raise a clear `RuntimeError` instead of hanging when the saver's loop is closed, stopped, or the process forked, and they cancel the abandoned work. `put` and `put_writes` called from the saver's own loop thread now raise `InvalidStateError` instead of deadlocking (the other sync methods already did).
- Engines built with `loop=` (`CockroachDBEngine(engine, loop=...)` or `CockroachDBEngine.from_engine(engine, loop=...)`) fail fast with a clear `RuntimeError` instead of hanging when that loop is closed, never started, stops or closes during a call, or the process forked (including an engine rebuilt in a child around the parent's loop). A loop that has not started yet gets a short grace period (`LOOP_START_TIMEOUT`, 1 s).
- `RetryPolicy` rejects NaN and infinity in its numeric fields, and `delay()` can no longer overflow for large attempt numbers or multipliers.
- The flat `jitter` / `retry_jitter` argument now raises `TypeError` for anything other than `True`, `False`, `0` or `1`. It used to be read by truthiness, so 0.3 became a jitter of 0.5. Use `RetryPolicy(jitter=...)` for a ratio.
- Retry warnings name the underlying driver error when an application wraps it, and never include SQL text or parameter values.
- `aadd_texts`, `add_texts`, `afrom_texts` and `from_texts` validate input (lengths, ids, duplicates, metadata JSON and `batch_size`) before calling the embedding model, so invalid input no longer pays for embedding calls. The namespace conflict check is a database query and still runs after embedding.
- Applying a vector index whose name already exists with different prefix columns (order or count) or a different partition size you set now logs a WARNING naming each difference, like the existing opclass warning, instead of doing nothing silently. Applying the same index again logs nothing. A partition size you leave unset accepts whatever the index has.
- Checkpointer setup logs its bootstrap step as "checkpointer setup" instead of a second "checkpointer migration 0".

## [0.4.0] - 2026-10-14

### Added
- `RetryPolicy`: one configurable object for which errors are retried and how, set on the engine and inherited by the vector store and chat history; checkpointers take one too. Exported defaults (`RETRYABLE_SQLSTATES`, `TRANSIENT_MESSAGES`, ...) and `get_sqlstate()`.
- Retries for 40001, 40003, every 08xxx code, 57P01, 58C00, 58C01 and 53300, plus connection loss reported without a code. Failed logins and SSL or configuration errors are never retried.
- Optional hang guard (`attempt_timeout`, `ddl_attempt_timeout`) that abandons and retries an attempt the server never answers.
- `aadd_embeddings`/`add_embeddings`, `amax_marginal_relevance_search_by_vector`, the full langchain-postgres filter grammar (`$between`, `$exists`, `$like`, `$ilike`, `$not`).
- `CockroachDBChatMessageHistory` accepts a shared `CockroachDBEngine` and has a public `acreate_table_if_not_exists()`.
- Checkpointer `from_conn_string` options: `retry_policy`, `connect_timeout`, `prepare_threshold`, `connect_kwargs`.
- `connect_timeout` on `CockroachDBEngine.from_connection_string` (default 10 seconds).
- `CockroachDBEngine.from_engine(engine, loop=...)`.
- `postgresql://` and `cockroachdb://` URL spellings are normalized to the psycopg driver.
- `examples/resilience.py`, end-to-end tests for every example, LangGraph checkpointer conformance tests, and integration tests that inject real CockroachDB faults.

### Fixed
- Errors were classified by psycopg2's `pgcode`, which psycopg 3 does not set, and by words like "connection" and "timeout" in any exception. Missing tables and statement timeouts were retried.
- The vector store never applied its retry settings; chat history and both checkpointers had no retries.
- Sync methods failed under concurrency ("bound to a different event loop") because every call ran its own event loop against a shared pool. They now share one background loop.
- Metadata filters broke on apostrophes, could carry injected SQL, and failed on boolean and null values. All values are bound parameters now.
- Vector indexes ignored the distance strategy and were always `vector_l2_ops`, so cosine and inner product searches never used them.
- `vector_search_beam_size` stayed set on pooled connections after a search.
- Chat history `add_messages` could leave partial writes and could duplicate messages on retry.
- MMR re-embedded every candidate through the embeddings API.
- `from_texts` failed with `ids` or vector store arguments.
- Concurrent checkpointer `setup()` could fail on a duplicate migration version, and calling the saver while iterating `list()` deadlocked.
- Running setup a second time failed with SQLSTATE 57000 when `autocommit_before_ddl` was off and the table was schema_locked, which is the default for new tables on v26. This hit `init_vectorstore_table` with `namespace_column` or `create_tsvector`, and chat history `create_table_if_not_exists`. Schema setup now runs one statement per implicit transaction.
- In pipeline mode, checkpointer `setup()` and `enable_ttl()`/`disable_ttl()` failed with `autocommit_before_ddl` off. That covered a fresh database and an upgrade that adds migrations. Every schema statement now runs in its own implicit transaction.
- After a session is canceled (`CANCEL SESSION`, or a connection dropped by a load balancer or drain), CockroachDB can answer the next query with SQLSTATE XXUUU "read tcp ...: i/o timeout". v25.4 always does; v26.3 sometimes does. The checkpointers raised it. It is now retried on a fresh connection.
- In a vector store with a namespace, adding a document whose id already belonged to another namespace overwrote that row and moved it into the writing namespace. Such ids now raise `ValueError` before anything is written, and the upsert never updates a row in another namespace.
- New connections set `gssencmode=disable` unless the URL or connect args choose otherwise. CockroachDB has no GSS encryption, and this avoids a Kerberos lookup that can crash forked workers on macOS.
- `adrop_vector_index()` and `drop_vector_index()` can be called without an index to drop the default-named index, as the upgrade note says.
- `from_texts(namespace=...)` now creates the namespace column.
- Two spellings of the same UUID in one call are rejected as duplicates.

### Changed
- psycopg 3 only: `psycopg2-binary` is no longer a dependency. Requires `langchain-core` 1.x and caps every dependency at its next major version. Python 3.10 to 3.14.
- Supports CockroachDB v25.4 or later; tested on v25.4 LTS and v26.3.
- The vector store's retry settings default to the engine's (5 attempts) instead of 3.
- `max_retries < 1` raises `ValueError` instead of never calling the function.
- Table, schema, column and index names must be plain SQL identifiers.
- Indexes created by 0.3.x for COSINE or INNER_PRODUCT should be dropped and applied again.
- `add_texts`/`add_embeddings` reject duplicate ids within one call (`ValueError`), and metadata that is not JSON serializable, including NaN and infinity (`TypeError`). Both checks run before anything is written. They used to fail partway, after earlier batches had committed.
- Range filters (`$gt`, `$gte`, `$lt`, `$lte`, `$between`) with a string value now compare as text, and only match string fields, like langchain-postgres. In 0.3.0, `{"year": {"$gte": "2020"}}` matched numeric fields; pass a number to compare numerically.
- Top-level keys next to `$and`/`$or` used to be ignored. They are now combined with AND, so results can narrow.
- The `retry_*` attributes on the engine and vector store are now read-only properties. Set them through `retry_policy` or the constructor.
- Chat message ids are generated by the client before the first attempt.
- `batch_size` is capped at 16,383. Long id lists are split automatically.

## [0.3.0] - 2026-07-15

### Fixed
- Hybrid search now actually executes. Setting `hybrid_search_config` on the
  vectorstore previously had no effect: searches ran pure vector similarity and
  the FTS half never fired (#7). `asimilarity_search_with_score` now runs the
  vector search and a `ts_rank` full-text search in parallel and fuses the
  results with the configured fusion method. Uses `plainto_tsquery` since
  CockroachDB does not support `websearch_to_tsquery`. The query text is passed
  as a bound parameter.

### Added
- `fts_language` parameter on `ainit_vectorstore_table` so the generated
  tsvector column can use a text search configuration other than english. It
  should match `HybridSearchConfig.fts_query_language`.
- `fetch_k` keyword argument on hybrid searches to control the candidate pool
  size fetched from each leg before fusion (default: `max(k * 4, 20)`).
- Score normalization for weighted sum fusion: vector distances and ts_rank
  scores are min-max normalized to [0, 1] before weighting, so the two scales
  are comparable regardless of distance strategy.
- `fts_rank_normalization` option on `HybridSearchConfig` exposing the ts_rank
  normalization bitmask, for example 1 or 32 to damp the rank bias toward
  long documents.

### Changed
- Default fusion method is now reciprocal rank fusion instead of weighted sum.
  RRF fuses by rank, so it does not depend on score scales and is the safer
  general purpose choice. Pass `fusion_type="weighted_sum"` to keep the old
  behavior. Since hybrid search never executed before this release, no
  working setup is affected.
- `HybridSearchConfig` now validates `fts_query_language` against a strict
  identifier pattern since the value is used in SQL.

## [0.2.1] - 2026-03-24

### Changed
- Checkpointer query performance optimization: replaced correlated subqueries
  with separate lightweight queries and Python-side aggregation. Eliminates
  `jsonb_agg`/`jsonb_build_object`/`encode(blob, 'hex')` overhead in SQL.
- Blob deserialization now uses raw BYTEA via binary cursor instead of
  hex-encoding in SQL and decoding in Python.
- `list()` now batch-fetches blobs and writes for all checkpoints in 2 queries
  (instead of 2 queries per checkpoint), reducing round trips from 2N+1 to 3.
- Enabled prepared statement caching (`prepare_threshold=5`) for both sync and
  async savers, allowing query plan reuse after 5 executions.

### Added
- CockroachDB row-level TTL support via `enable_ttl()` / `disable_ttl()`
  (sync) and `aenable_ttl()` / `adisable_ttl()` (async) methods. Uses
  `ttl_expiration_expression` (recommended) to avoid full table rewrites.
  Adds `created_at` column to all checkpoint tables via migration.
- Checkpointer performance benchmark script (`tests/performance/bench_checkpointer.py`)

## [0.2.0] - 2026-02-19

### Added
- LangGraph checkpointer: `CockroachDBSaver` and `AsyncCockroachDBSaver` for
  persisting LangGraph workflow state (short-term memory, human-in-the-loop,
  fault tolerance). Uses JSONB aggregation instead of multidimensional arrays
  for CockroachDB compatibility.
- Multi-tenancy: opt-in namespace column on vectorstore for tenant isolation.
  All CRUD and search operations are scoped when `namespace` is set.
- Vectorstore standard tests compliance (25/25 LangChain standard tests passing)
- Documentation: checkpointer guide, multi-tenancy guide, API reference,
  runnable examples for both features
- Updated quickstart example to demonstrate all vectorstore feature table columns
  (delete by ID, search by vector, search with score, IDs in add documents)

### Changed
- Clarified isolation level support: works with both SERIALIZABLE (default,
  recommended) and READ COMMITTED
- Added LangChain official integration doc links to README and docsite
- Test suite expanded from 92 to 177 tests

## [0.1.0] - 2026-02-01

### Added
- Initial implementation of langchain-cockroachdb
- CockroachDBEngine for connection management
- AsyncCockroachDBVectorStore and CockroachDBVectorStore for vector operations
- C-SPANN vector index support with configurable partitions
- Multiple distance strategies (cosine, L2, inner product)
- Metadata filtering with complex operators ($and, $or, $gt, $lt, $in, etc.)
- Hybrid search combining FTS and vector similarity
- Chat message history persistence
- Comprehensive unit and integration tests
- Development and contributing guidelines
