# BOTH TOGETHER, IN POSTGRESQL: memory that survives the end of the program.
#
#   START -> remember -> reply -> END
#
#   - The checkpointer keeps the messages of one chat (short-term memory).
#   - The store keeps facts about a user for all of their chats (long-term memory).
#
# Start the database, then run the program several times:
#   docker compose up -d --wait
#   uv run 03_postgres.py anna chat-1 "remember I like pizza"
#   uv run 03_postgres.py anna chat-1 "hello again"    same chat: knows the messages and the fact
#   uv run 03_postgres.py anna chat-2 "a new chat"     new chat: knows only the fact
#   uv run 03_postgres.py ben chat-1 "hi"              other user: knows nothing

import sys
import uuid
from dataclasses import dataclass
from operator import add
from typing import Annotated, TypedDict

# The PostgreSQL versions of InMemorySaver and InMemoryStore. They have the same methods,
# so the graph itself doesn't need to know where its data is saved.
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.postgres import PostgresStore

# postgresql://user:password@host:port/database, with the values from compose.yaml.
DB_URI = "postgresql://postgres:postgres@localhost:5442/langgraph"


class State(TypedDict):
    message: str  # input: what the user says now
    history: Annotated[list[str], add]  # all messages of this chat; "add" appends
    reply: str  # output


@dataclass
class Context:
    user_id: str


# Fills both kinds of memory.
def remember(state: State, runtime: Runtime[Context]):
    message = state["message"]

    # Long-term: we decide what is worth keeping. Here, that is any message that starts
    # with "remember ". A real agent would often let an LLM decide.
    if message.startswith("remember "):
        fact = message.removeprefix("remember ")
        # A random key, so that a new fact never replaces an older one.
        key = str(uuid.uuid4())
        runtime.store.put((runtime.context.user_id, "memories"), key, {"text": fact})

    # Short-term: just return it. The checkpointer saves the state by itself.
    return {"history": [message]}


# Shows what each kind of memory knows.
def reply(state: State, runtime: Runtime[Context]):
    facts = runtime.store.search((runtime.context.user_id, "memories"))
    return {
        "reply": (
            "This chat (checkpointer): " + str(state["history"]) + "\n"
            "About you (store):        " + str([f.value["text"] for f in facts])
        )
    }


builder = StateGraph(State, context_schema=Context)
builder.add_node("remember", remember)
builder.add_node("reply", reply)
builder.add_edge(START, "remember")
builder.add_edge("remember", "reply")
builder.add_edge("reply", END)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit('Usage: uv run 03_postgres.py USER CHAT "MESSAGE"')
    user, chat, message = sys.argv[1:]

    # "with" opens the database connections and closes them at the end, even after an error.
    with (
        PostgresSaver.from_conn_string(DB_URI) as checkpointer,
        PostgresStore.from_conn_string(DB_URI) as store,
    ):
        # Creates the tables on the first run. Later runs find them and change nothing.
        checkpointer.setup()
        store.setup()

        app = builder.compile(checkpointer=checkpointer, store=store)

        result = app.invoke(
            {"message": message},
            # The checkpointer looks only at the thread_id, not at the user. If Anna and Ben
            # both used "chat-1", they would share one chat. The user name prevents that.
            {"configurable": {"thread_id": user + ":" + chat}},
            context=Context(user_id=user),
        )
        print(result["reply"])
