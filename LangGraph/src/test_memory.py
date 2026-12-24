
from agent import graph
from langchain_core.messages import HumanMessage

# First conversation
config = {"configurable": {"thread_id": "memory_test_001"}}

task = "Write Python code that prints Hello World."

print("--- Starting Graph ---")

for update in graph.stream(
    {"messages": [HumanMessage(content=task)]},
    config=config,
    stream_mode="updates",
):
    print("Executed:", list(update.keys()))

# Retrieve the saved checkpoint
snapshot = graph.get_state(config)

print("\n--- Saved Memory ---")
print("Original Task:", snapshot.values["messages"][0].content)
print("Saved Code:", snapshot.values["current_code"])
print("Next Node:", snapshot.next)

# Retrieve the same thread again
restored = graph.get_state(config)

assert restored.values["current_code"] == snapshot.values["current_code"]
assert restored.values["messages"] == snapshot.values["messages"]

print("\nSame thread memory restored: True")

# Check a different conversation
new_config = {"configurable": {"thread_id": "memory_test_002"}}
new_snapshot = graph.get_state(new_config)

assert not new_snapshot.values

print("Different thread has independent memory: True")
print("\nMemory Test PASSED!")
