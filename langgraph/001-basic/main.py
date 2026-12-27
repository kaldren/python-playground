# A minimal LangGraph program: a graph with a single step that builds a greeting.
#
#   START -> greet -> END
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


# 1. STATE: the data that flows through the graph.
# At runtime this is a normal dict, e.g. {"name": "Ada", "reply": "Hello, Ada!"}.
# total=False makes every key optional. We need that because "reply" doesn't
# exist yet when the graph starts; the greet node adds it.
class Greeting(TypedDict, total=False):
    name: str  # input: who to greet
    reply: str  # output: filled in by the greet node


# 2. NODE: one step of work.
# A node receives the current state and returns only the keys it wants to change.
# LangGraph merges the returned dict into the state, so "name" is kept even
# though it isn't returned here.
def greet(state: Greeting):
    return {"reply": "Hello, " + state["name"] + "!"}


# 3. GRAPH: connect the pieces.
# Passing Greeting tells the graph what its state looks like.
builder = StateGraph(Greeting)

# Register the function as a node. "greet" in quotes is the node's name, which
# the edges refer to; the second argument is the function to run.
builder.add_node("greet", greet)

# Edges set the order: begin with "greet", then finish.
builder.add_edge(START, "greet")
builder.add_edge("greet", END)

# compile() checks the structure (e.g. that edges point to nodes that exist)
# and turns the builder into an app that can be run.
app = builder.compile()


# 4. RUN: invoke() takes the initial state, runs the graph from START to END,
# and returns the final state: {"name": "Ada", "reply": "Hello, Ada!"}.
result = app.invoke({"name": "Ada"})

# Pick the greeting out of the final state. Prints: Hello, Ada!
print(result["reply"])
