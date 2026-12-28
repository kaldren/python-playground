# CHECKPOINTERS: LangGraph saves the state of a graph for you.
#
# In 001-basic, the state was gone as soon as invoke() returned. With a checkpointer,
# LangGraph saves a snapshot of the state after every step. One snapshot is called a
# "checkpoint". Think of save points in a video game.
#
# Checkpoints are grouped into "threads". A thread is one conversation or one job, and
# you choose its name: the thread_id. Same thread_id: continue. New thread_id: start empty.
#
# This file shows what you can do with that:
#   1. Memory:         a second call remembers the first one
#   2. History:        look at every saved checkpoint
#   3. Time travel:    go back to an old checkpoint and continue differently
#   4. Human approval: pause the graph, and continue when a person has answered
#   5. Crash recovery: continue after an error without repeating finished steps
#
# Run it with:
#   uv run 01_checkpointer.py

from operator import add
from typing import Annotated, TypedDict

# InMemorySaver is the simplest checkpointer: it keeps the checkpoints in RAM, so they
# are lost when the program ends. 03_postgres.py saves them in a database instead.
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


# --- The first graph: START -> save_message -> reply -> END ---


class Chat(TypedDict):
    message: str  # input: what the user says now
    # Normally, a value that a node returns REPLACES the old value in the state.
    # Annotated[..., add] changes that: "add" is a reducer, a function that combines the
    # old and the new value. For lists, add means old + new, so the list grows.
    # Without it, each new message would overwrite the previous ones.
    history: Annotated[list[str], add]
    reply: str  # output


def save_message(state: Chat):
    # Return only the new item. The reducer appends it to the saved list.
    return {"history": [state["message"]]}


# A real chatbot would call an LLM here. Plain code keeps the example free and predictable.
def reply(state: Chat):
    return {"reply": "You told me: " + ", ".join(state["history"])}


builder = StateGraph(Chat)
builder.add_node("save_message", save_message)
builder.add_node("reply", reply)
builder.add_edge(START, "save_message")
builder.add_edge("save_message", "reply")
builder.add_edge("reply", END)

# This argument is all it takes to turn on checkpoints. The nodes don't change.
chat = builder.compile(checkpointer=InMemorySaver())


print("=== 1. Memory ===")

# The config says which thread to use. With a checkpointer, a thread_id is required.
anna = {"configurable": {"thread_id": "anna-chat"}}
ben = {"configurable": {"thread_id": "ben-chat"}}

print(chat.invoke({"message": "I like pizza"}, anna)["reply"])

# We send only the new message. LangGraph loads the last checkpoint of the thread first,
# so "I like pizza" is still in the history.
print(chat.invoke({"message": "I live in Sofia"}, anna)["reply"])

# Another thread knows nothing about Anna's messages.
print(chat.invoke({"message": "I like sushi"}, ben)["reply"])


print("\n=== 2. History ===")

# get_state() returns the newest checkpoint of a thread.
#   .values: the state
#   .next:   the nodes that would run next; empty means the graph is finished
latest = chat.get_state(anna)
print("Newest state:", latest.values)
print("Next nodes:  ", latest.next)

# get_state_history() returns all checkpoints, newest first. reversed() makes it easier
# to read. Each invoke() made four: one for the input, one before the first node, and one
# after each of the two nodes.
checkpoints = list(chat.get_state_history(anna))
for checkpoint in reversed(checkpoints):
    print(
        "step", checkpoint.metadata["step"],
        "| next:", checkpoint.next,
        "| history:", checkpoint.values.get("history"),
    )


print("\n=== 3. Time travel ===")

# Find the newest checkpoint where "reply" was about to run.
before_reply = next(c for c in checkpoints if c.next == ("reply",))

# update_state() doesn't change the old checkpoint. It creates a new one that branches off
# from it, and returns the config that points to the new one. The reducer applies here
# too, so this text is appended to the history.
branch = chat.update_state(before_reply.config, {"history": ["I have a cat"]})

# None as input means "no new input, just continue from this checkpoint". Only "reply"
# runs, because save_message was already done at that point.
print(chat.invoke(None, branch)["reply"])


# --- The second graph: START -> pack -> approve -> ship -> END ---


class Order(TypedDict):
    item: str
    approved: bool
    status: str


def pack(state: Order):
    print("  [pack] packing the " + state["item"])
    return {"status": "packed"}


# interrupt() pauses the graph here and hands the question to whoever called invoke().
# The checkpoint keeps the paused state, so the answer can come much later.
# When it comes, this node runs again FROM ITS FIRST LINE, and interrupt() then returns
# the answer. So don't put anything before interrupt() that must not happen twice.
def approve(state: Order):
    answer = interrupt("Ship the " + state["item"] + "? (yes/no)")
    return {"approved": answer == "yes"}


def after_approve(state: Order):
    return "ship" if state["approved"] else END


# Fails the first time, to simulate a problem such as a lost network connection.
ship_attempts = 0


def ship(state: Order):
    global ship_attempts
    ship_attempts += 1
    print("  [ship] attempt " + str(ship_attempts))
    if ship_attempts == 1:
        raise ConnectionError("the delivery service is offline")
    return {"status": "shipped"}


builder = StateGraph(Order)
builder.add_node("pack", pack)
builder.add_node("approve", approve)
builder.add_node("ship", ship)
builder.add_edge(START, "pack")
builder.add_edge("pack", "approve")
builder.add_conditional_edges("approve", after_approve, ["ship", END])
builder.add_edge("ship", END)
orders = builder.compile(checkpointer=InMemorySaver())


print("\n=== 4. Human approval ===")

order = {"configurable": {"thread_id": "order-1"}}

# This returns as soon as the graph reaches interrupt(). The question is in "__interrupt__".
result = orders.invoke({"item": "laptop"}, order)
print("The graph asks:", result["__interrupt__"][0].value)
print("It is paused before:", orders.get_state(order).next)

# Command(resume=...) delivers the answer and continues the paused graph.
# "pack" doesn't run again. "ship" fails, which leads to part 5.
print("We answer: yes")
try:
    orders.invoke(Command(resume="yes"), order)
except ConnectionError as error:
    print("The graph crashed:", error)


print("\n=== 5. Crash recovery ===")

# The checkpoint from before the crash is still there, and it knows what is left to do.
print("Still to do:", orders.get_state(order).next)

# Continue with None, as in part 3. Only "ship" runs: the laptop isn't packed twice and
# nobody has to approve again. With slow or paid LLM steps, this saves time and money.
print("Status:", orders.invoke(None, order)["status"])
