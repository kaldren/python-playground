# 003-store

How LangGraph remembers things, in three small programs. No LLM and no API key needed.

| | Checkpointer | Store |
| --- | --- | --- |
| Saves | The whole graph state | Whatever you choose |
| When | Automatically, after every step | When your code calls `put()` |
| Visible in | One thread (one chat or job) | All threads |
| Use it for | Chat history, human approval, crash recovery, time travel | User preferences, facts, shared knowledge |

Most real apps use both. The official docs: [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence).

## Run

Read and run the files in this order. The first two keep everything in RAM:

```bash
cd langgraph/003-store
uv run 01_checkpointer.py
uv run 02_store.py
```

The third one saves to PostgreSQL in a container, so Docker must be running:

```bash
docker compose up -d --wait
uv run 03_postgres.py anna chat-1 "remember I like pizza"
uv run 03_postgres.py anna chat-1 "hello again"   # same chat: knows the messages and the fact
uv run 03_postgres.py anna chat-2 "a new chat"    # new chat: knows only the fact
uv run 03_postgres.py ben chat-1 "hi"             # other user: knows nothing
```

## Look inside the database

```bash
# What the store saved
docker compose exec postgres psql -U postgres -d langgraph -c "SELECT prefix, key, value FROM store"

# What the checkpointer saved: one row per checkpoint
docker compose exec postgres psql -U postgres -d langgraph -c "SELECT thread_id, metadata->>'step' AS step, checkpoint_id FROM checkpoints ORDER BY checkpoint_id"
```

## Stop

```bash
docker compose down      # keeps the data
docker compose down -v   # deletes the data
```
