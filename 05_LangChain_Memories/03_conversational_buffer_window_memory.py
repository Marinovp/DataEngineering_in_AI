from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call
from langgraph.checkpoint.memory import InMemorySaver

# Function from the common folder
from common.llm_setup import get_llm

llm = get_llm()

# k=2 is how many exchanges it will remember
k = 5


@wrap_model_call
def window_memory(request, handler):
    last_message = request.messages[-(2 * k + 1) :]
    return handler(request.override(messages=last_message))


agent = create_agent(
    model=llm,
    checkpointer=InMemorySaver(),
    middleware=[window_memory],
)

config = {"configurable": {"thread_id": "demo"}}


def predict(text):
    response = agent.invoke({"messages": text}, config=config)
    return response["messages"][-1].content


print("First Message")
response1 = predict("Hi, Im Marino and Im a Data Engineer")
print(response1)

print("Second Message")
response2 = predict("I work at Google")
print(response2)

print("Third Message")
response3 = predict("I specialize in GenAI using langchain")
print(response3)

print("Fourth Message")
response4 = predict("Whats my name?")
print(response4)

print("\n" + "=" * 60)
print("What model could see for the fourth message")
messages = agent.get_state(config).values["messages"]

for message in messages[-(2 * k + 2) : -1]:
    print(f"{message.type}: {message.content}")
