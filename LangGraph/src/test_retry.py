from agent import graph
from langchain_core.messages import HumanMessage, AIMessage

config = {"configurable": {"thread_id": "retry_test_001"}}

# Start with a normal development task
task = "Write Python code to add 5 and 3 and print the result."

for update in graph.stream(
    {"messages": [HumanMessage(content=task)]},
    config=config,
    stream_mode="updates",
):
    print("Executed:", list(update.keys()))

# Confirm that the graph stopped before QA
snapshot = graph.get_state(config)
print("\nInitial pause:", snapshot.next)

assert snapshot.next == ("QA_Engineer",)

# Simulate QA rejecting the first attempt
graph.update_state(
    config,
    {
        "messages": [
            AIMessage(
                content="Status: REJECTED. Simulated QA failure.",
                name="QA_Engineer",
            )
        ],
        "review_status": "rejected",
        "feedback": (
            "Rewrite the Python script. "
            "It must calculate 5 + 3 and print 8."
        ),
    },
    as_node="QA_Engineer",
)

# Resume the graph after the simulated rejection
print("\n--- Retrying after rejection ---")

for update in graph.stream(
    None,
    config=config,
    stream_mode="updates",
):
    print("Executed:", list(update.keys()))

# Check whether the Developer produced another solution
snapshot = graph.get_state(config)

print("\nFinal pause:", snapshot.next)
print("\nRevised Developer Code:")
print(snapshot.values["current_code"])