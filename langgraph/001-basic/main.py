from typing import TypedDict
from langgraph.graph import START, END, StateGraph


class Greeting(TypedDict, total=False):
    name: str
    reply: str


def greet(state: Greeting):
    return {"reply": "Hello, " + state["name"] + "!"}


builder = StateGraph(Greeting)
builder.add_node("greet", greet)
builder.add_edge(START, "greet")
builder.add_edge("greet", END)
app = builder.compile()

result = app.invoke({"name": "Ada"})
print(result["reply"])
