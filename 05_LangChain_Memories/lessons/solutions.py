"""Solutions for practice.py: try the exercises yourself first!

From the chapter folder: python lessons/solutions.py
No API calls. NameBot is a pretend model that knows your name only if
it can see it in the messages it was sent.
"""

from langchain.agents import create_agent
from langchain.agents.middleware import (
    SummarizationMiddleware,
    dynamic_prompt,
    wrap_model_call,
)
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.checkpoint.memory import InMemorySaver
from name_bot import NameBot

llm = NameBot()


def header(title):
    print(f"\n{'=' * 10} {title} {'=' * 10}")


# Exercise 1: an agent with no memory
# Each invoke starts from nothing, so the second call never sees the first message.
header("Exercise 1")
agent = create_agent(model=llm)
agent.invoke({"messages": "Hi, I'm Marino"})
response = agent.invoke({"messages": "What is my name?"})
answer = response["messages"][-1].content
print(answer)
assert answer == "I don't know your name."

# Exercise 2: buffer memory
# The checkpointer saves every message. The thread_id says which conversation to load.
header("Exercise 2")
agent = create_agent(model=llm, checkpointer=InMemorySaver())
config = {"configurable": {"thread_id": "demo"}}
agent.invoke({"messages": "Hi, I'm Marino"}, config=config)
response = agent.invoke({"messages": "What is my name?"}, config=config)
answer = response["messages"][-1].content
for message in response["messages"]:
    print(f"{message.type}: {message.content}")
assert answer == "Your name is Marino."
assert len(response["messages"]) == 4

# Exercise 3: two conversations, one agent
# Each thread_id has its own history, so chat-2 knows nothing about chat-1.
header("Exercise 3")
agent = create_agent(model=llm, checkpointer=InMemorySaver())
chat_1 = {"configurable": {"thread_id": "chat-1"}}
chat_2 = {"configurable": {"thread_id": "chat-2"}}
agent.invoke({"messages": "Hi, I'm Marino"}, config=chat_1)
same_chat = agent.invoke({"messages": "What is my name?"}, config=chat_1)["messages"][-1].content
new_chat = agent.invoke({"messages": "What is my name?"}, config=chat_2)["messages"][-1].content
print("chat-1:", same_chat)
print("chat-2:", new_chat)
assert same_chat == "Your name is Marino."
assert new_chat == "I don't know your name."

# Exercise 4: migrate old code
# ConversationChain + ConversationBufferMemory -> create_agent + InMemorySaver
# conversation.predict(input=...)              -> your own ask()
header("Exercise 4")


def ask(agent, text, thread_id="demo"):
    config = {"configurable": {"thread_id": thread_id}}
    response = agent.invoke({"messages": text}, config=config)
    return response["messages"][-1].content


agent = create_agent(model=llm, checkpointer=InMemorySaver())
ask(agent, "Hi, I'm Marino")
answer = ask(agent, "What is my name?")
print(answer)
assert answer == "Your name is Marino."

# Exercise 5: fix the bug
# buggy_ask built a new InMemorySaver on every call, so each call had an empty memory.
# Build the agent once, outside the function, and reuse it.
header("Exercise 5")
agent = create_agent(model=llm, checkpointer=InMemorySaver())


def fixed_ask(text):
    config = {"configurable": {"thread_id": "demo"}}
    response = agent.invoke({"messages": text}, config=config)
    return response["messages"][-1].content


fixed_ask("Hi, I'm Marino")
answer = fixed_ask("What is my name?")
print(answer)
assert answer == "Your name is Marino."

# Exercise 6: window memory
# With k = 1 the model gets at most 3 messages, so the first one is dropped.
header("Exercise 6")
sent = []
k = 1


@wrap_model_call
def window_memory(request, handler):
    last_messages = request.messages[-(2 * k + 1) :]
    sent.append(len(last_messages))
    return handler(request.override(messages=last_messages))


agent = create_agent(model=llm, checkpointer=InMemorySaver(), middleware=[window_memory])
ask(agent, "Hi, I'm Marino")
ask(agent, "I work at Google")
answer = ask(agent, "What is my name?")
print(answer)
print("messages sent each time:", sent)
assert answer == "I don't know your name."
assert sent == [1, 3, 3]

# Exercise 7: choose k
# Three exchanges come before the question, and the name is in the oldest one: k = 3.
# With k = 2 only the last 5 messages are sent, and the name is dropped.
header("Exercise 7")
k = 3
agent = create_agent(model=llm, checkpointer=InMemorySaver(), middleware=[window_memory])
ask(agent, "Hi, I'm Marino")
ask(agent, "I work at Google")
ask(agent, "I use LangChain")
answer = ask(agent, "What is my name?")
print(f"k = {k}: {answer}")
assert answer == "Your name is Marino."
assert k == 3

# Exercise 8: summary memory
# Before the third model call there are 5 messages, so the oldest 3 become a summary.
# The summary replaces them in the saved history. If it leaves out a fact, it's gone.
header("Exercise 8")
summary_llm = FakeListChatModel(responses=["The user is Marino."])
summary = SummarizationMiddleware(
    model=summary_llm,
    trigger=("messages", 4),
    keep=("messages", 2),
)
agent = create_agent(model=llm, checkpointer=InMemorySaver(), middleware=[summary])
ask(agent, "Hi, I'm Marino")
ask(agent, "I work at Google")
answer = ask(agent, "What is my name?")
print(answer)

config = {"configurable": {"thread_id": "demo"}}
messages = agent.get_state(config).values["messages"]
print("--- saved messages ---")
for message in messages:
    print(f"{message.type}: {message.content}")
assert answer == "Your name is Marino."
assert "The user is Marino." in messages[0].content
assert len(messages) == 4

# Exercise 9: entity memory, part 1: collect the facts
# A chain turns the message into "name: fact" lines, and the loop stores them in a dict.
header("Exercise 9")
entities = {}
extract_prompt = PromptTemplate.from_template(
    "List each person, company or tool in the message.\n"
    "Write one per line, as name: fact\n"
    "Message: {text}"
)
extract_llm = FakeListChatModel(
    responses=["Marino: a data engineer\nGoogle: where Marino works"]
)
extract_chain = extract_prompt | extract_llm | StrOutputParser()


def save_entities(text):
    reply = extract_chain.invoke({"text": text})
    for line in reply.splitlines():
        name, fact = line.split(": ", 1)
        entities[name] = fact


save_entities("Hi, I'm Marino. I'm a data engineer at Google.")
print(entities)
assert entities == {"Marino": "a data engineer", "Google": "where Marino works"}

# Exercise 10: entity memory, part 2: use the facts
# The facts travel in the system prompt, so no chat history is needed.
header("Exercise 10")


@dynamic_prompt
def entity_prompt(request):
    return f"Facts you know: {entities}"


agent = create_agent(model=llm, middleware=[entity_prompt])
answer = ask(agent, "What is my name?", thread_id="brand-new")
print(answer)
assert answer == "Your name is Marino."
