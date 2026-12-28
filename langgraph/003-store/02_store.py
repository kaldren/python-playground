# STORES: you save facts yourself, and every thread can read them.
#
# A checkpointer remembers only within one thread. If Anna starts a new chat, the graph
# has forgotten her. A store solves that: it is a small database for things that should
# outlive a single conversation, such as user preferences.
#
#                 Checkpointer                 Store
#   Saves         the whole graph state        whatever you choose
#   When          automatically, every step    when your code calls put()
#   Visible in    one thread                   all threads
#   Known as      short-term memory            long-term memory
#
# Run it with:
#   uv run 02_store.py

from dataclasses import dataclass
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime

# Like InMemorySaver, this one lives in RAM and is empty again after the program ends.
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()


print("=== 1. A store without a graph ===")

# Every item has three parts:
#   namespace: a tuple of strings that works like a folder path: anna/memories
#   key:       the name of the item, unique within its namespace, like a file name
#   value:     a dictionary with the data
store.put(("anna", "memories"), "food", {"text": "likes pizza", "kind": "preference"})
store.put(("anna", "memories"), "city", {"text": "lives in Sofia", "kind": "fact"})
store.put(("ben", "memories"), "food", {"text": "likes sushi", "kind": "preference"})

# get() reads one item by its exact key. It returns None if there is no such item.
item = store.get(("anna", "memories"), "food")
print("get:", item.value)

# The same namespace and key again: the old value is replaced, not extended.
store.put(("anna", "memories"), "food", {"text": "likes pasta", "kind": "preference"})
print("after a second put:", store.get(("anna", "memories"), "food").value)

# search() returns all items in a namespace, but at most 10 unless you set limit.
# Ben's item isn't here, because it is in another namespace.
print("search:", [i.value["text"] for i in store.search(("anna", "memories"))])

# filter keeps only the items whose value matches.
facts = store.search(("anna", "memories"), filter={"kind": "fact"})
print("search with filter:", [i.value["text"] for i in facts])

# A store can also search by meaning, so that "What does she eat?" finds "likes pasta".
# That needs an embedding model, which we leave out here:
# https://docs.langchain.com/oss/python/langgraph/stores#semantic-search

print("namespaces:", store.list_namespaces())

store.delete(("anna", "memories"), "city")
print("after delete:", [i.value["text"] for i in store.search(("anna", "memories"))])


print("\n=== 2. A store in a graph ===")


class State(TypedDict):
    greeting: str


# The context holds values that stay the same during a run, such as who the user is.
# They are not part of the state, so nodes can't change them and they aren't checkpointed.
@dataclass
class Context:
    user_id: str


# A node that has a "runtime" parameter gets it from LangGraph automatically.
#   runtime.context: the Context object that was passed to invoke()
#   runtime.store:   the store that was passed to compile()
def greet(state: State, runtime: Runtime[Context]):
    user_id = runtime.context.user_id

    # The user ID in the namespace keeps the memories of different users apart.
    memories = runtime.store.search((user_id, "memories"))
    known = ", ".join(m.value["text"] for m in memories) or "nothing yet"
    return {"greeting": "Hello " + user_id + "! I know about you: " + known}


builder = StateGraph(State, context_schema=Context)
builder.add_node("greet", greet)
builder.add_edge(START, "greet")
builder.add_edge("greet", END)

# There is no checkpointer here: a store works without one. 03_postgres.py uses both.
app = builder.compile(store=store)

for user in ["anna", "ben", "carla"]:
    print(app.invoke({}, context=Context(user_id=user))["greeting"])
