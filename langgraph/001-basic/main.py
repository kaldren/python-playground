# A minimal LangGraph program: a graph with two steps that build a greeting.
#
#   START -> greet -> add_age -> END
#
# LangGraph models a program as a graph:
#   - state: the data that is shared by all steps
#   - nodes: the steps, which are plain Python functions
#   - edges: the arrows that say which step runs next

# TypedDict describes which keys a dictionary has and the type of each value.
from typing import TypedDict

# StateGraph is the builder used to define the graph.
# START and END are built-in markers for where the graph begins and finishes.
from langgraph.graph import START, END, StateGraph


# --- What is a TypedDict? ---
#
# A plain dict can hold anything, so nothing tells you which keys to expect:
#
#   user = {"name": "Ada", "age": 36}
#
# A TypedDict describes the expected keys and the type of each value:
#
#   class User(TypedDict):
#       name: str
#       age: int
#
# Example 1: it is still a normal dict. You create and read it the same way.
#
#   user: User = {"name": "Ada", "age": 36}
#   user["name"]   # "Ada"
#   type(user)     # <class 'dict'>
#
# Example 2: your editor or a type checker (mypy, pyright) can spot mistakes.
#
#   user: User = {"name": "Ada", "age": "old"}   # wrong type: age must be an int
#   user["nmae"]                                 # typo: User has no such key
#
# Example 3: Python itself does NOT check the types when the program runs.
#
#   user: User = {"name": "Ada", "age": "old"}   # runs without any error
#
# Example 4: all keys are required by default; total=False makes them optional.
#
#   user: User = {"name": "Ada"}                 # type checker: "age" is missing
#
#   class PartialUser(TypedDict, total=False):
#       name: str
#       age: int
#
#   user: PartialUser = {"name": "Ada"}          # fine
#   user["age"]                                  # KeyError: it was never set
#   user.get("age")                              # None: safe way to read it


# 1. STATE: the data that flows through the graph.
# At runtime this is a normal dict, e.g. {"name": "Ada", "age": 36, "reply": "..."}.
# "reply" doesn't exist yet when the graph starts; the greet node adds it. That
# works because Python doesn't enforce the required keys (see example 3).
class Greeting(TypedDict):
    name: str  # input: who to greet
    age: int  # input: their age, used by the add_age node
    reply: str  # output: created by greet, extended by add_age


# 2. NODES: each one is a step of work.
# A node receives the current state and returns only the keys it wants to change.
#
# Does the return update the state? Yes, but not directly: it hands LangGraph a
# dict of changes, and LangGraph merges them in after the function finishes.
#
#   state before greet:  {"name": "Ada", "age": 36}
#   greet returns:       {"reply": "Hello, Ada!"}
#   state after merge:   {"name": "Ada", "age": 36, "reply": "Hello, Ada!"}
#
# The next node (add_age) sees the merged state. After the last node, the merged
# state is what invoke() returns.
#
# What happens to each key:
#   - returned and new:             added (like "reply" here)
#   - returned and already there:   replaced ({"name": "Bob"} would overwrite "Ada")
#   - not returned:                 left as it was (like "name" here)
#
# Replacing is the default. A key can instead have a "reducer", a function that
# combines the old and new values, e.g. to append messages to a chat history.
#
# Don't change the state directly (state["reply"] = "..."). LangGraph takes its
# updates from the returned dict, so always return your changes.
def greet(state: Greeting):
    # Read "name" from the state, and return the update for "reply".
    return {"reply": "Hello, " + state["name"] + "!"}


# The second node runs after greet, so it can read the "reply" that greet made.
# It returns "reply" again, and the longer text replaces the old one.
# str() is needed because age is an int, and + can't join text and a number.
def add_age(state: Greeting):
    return {"reply": state["reply"] + " You are " + str(state["age"]) + " years old."}


# 3. GRAPH: connect the pieces.
# Passing Greeting tells the graph what its state looks like.
builder = StateGraph(Greeting)

# Register the function as a node. "greet" in quotes is the node's name, which
# the edges refer to; the second argument is the function to run.
builder.add_node("greet", greet)

# The second step. A verb like "add_age" keeps the node distinct from the "age" key.
builder.add_node("add_age", add_age)

# Edges set the order: begin with "greet", then "add_age", then finish.
builder.add_edge(START, "greet")
builder.add_edge("greet", "add_age")
builder.add_edge("add_age", END)

# compile() checks the structure (e.g. that edges point to nodes that exist)
# and turns the builder into an app that can be run.
app = builder.compile()


# 4. RUN: invoke() takes the initial state, runs the graph from START to END,
# and returns the final state with all three keys: name, age and reply.
result = app.invoke({"name": "Kaloyan", "age": 33})

# Pick the greeting out of the final state.
# Prints: Hello, Kaloyan! You are 33 years old.
print(result["reply"])
