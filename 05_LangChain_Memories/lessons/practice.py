"""Practice for the LangChain memory source files.

From the chapter folder, run: python lessons/practice.py
Follow README.md: Exercises 1 -> 10, then live_practice.py.
Replace each TODO print with your code. Checks for each exercise are in README.md.

No API calls: NameBot is a pretend model that knows your name only if it can see it
in the messages it was sent. FakeListChatModel replies with the text you give it.
Solutions: solutions.py (open only after trying).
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


# ---------------------------------------------------------------------------
# Exercise 1: an agent with no memory
# 1. Build agent = create_agent(model=llm)   (no checkpointer, no config)
# 2. Invoke it with "Hi, I'm Marino", then with "What is my name?".
# 3. Put the text of the second reply in `answer` and print it.
# GUESS FIRST: will it know your name?
# ---------------------------------------------------------------------------
header("Exercise 1")
print("TODO: Exercise 1: ask an agent with no memory.")


# ---------------------------------------------------------------------------
# Exercise 2: buffer memory (source: 01_conversational_buffer_memory.py)
# 1. Build the same agent, but add checkpointer=InMemorySaver().
# 2. Create a config with the thread_id "demo".
# 3. Send the same two messages, passing config=config both times.
# Name the second result `response` and its text `answer`.
# Then loop over response["messages"] and print each type and content.
# ---------------------------------------------------------------------------
header("Exercise 2")
print("TODO: Exercise 2: give the agent buffer memory.")


# ---------------------------------------------------------------------------
# Exercise 3: two conversations, one agent
# 1. Build one agent with a checkpointer.
# 2. Say "Hi, I'm Marino" using the thread_id "chat-1".
# 3. Ask "What is my name?" in "chat-1" (name the text `same_chat`)
#    and in "chat-2" (name the text `new_chat`). Print both.
# GUESS FIRST: what will each one say?
# ---------------------------------------------------------------------------
header("Exercise 3")
print("TODO: Exercise 3: ask in two different threads.")


# ---------------------------------------------------------------------------
# Exercise 4: migrate old code
# This is the old LangChain style from the video. It no longer works:
#
#   conversation = ConversationChain(llm=llm, memory=ConversationBufferMemory())
#   conversation.predict(input="Hi, I'm Marino")
#   answer = conversation.predict(input="What is my name?")
#
# 1. Write def ask(agent, text, thread_id="demo"): invoke the agent and return only
#    the text of the last message. You will reuse ask() in Exercises 5 to 10.
# 2. Build an agent with memory and use ask() to send the two messages.
# Name the last reply `answer`.
# ---------------------------------------------------------------------------
header("Exercise 4")
print("TODO: Exercise 4: write ask() and replace the old code.")


# ---------------------------------------------------------------------------
# Exercise 5: fix the bug
# This agent has a checkpointer and a thread_id, but it still forgets. Why?
# Write a fixed version and name the last reply `answer`.
# Hint: how many InMemorySaver objects does this create?
# ---------------------------------------------------------------------------
header("Exercise 5")


def buggy_ask(text):
    agent = create_agent(model=llm, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "demo"}}
    response = agent.invoke({"messages": text}, config=config)
    return response["messages"][-1].content


buggy_ask("Hi, I'm Marino")
print("buggy:", buggy_ask("What is my name?"))
print("TODO: Exercise 5: fix the forgetting agent.")


# ---------------------------------------------------------------------------
# Exercise 6: window memory (source: 03_conversational_buffer_window_memory.py)
# 1. Set k = 1 and write window_memory with @wrap_model_call.
#    Keep only the last 2 * k + 1 messages.
# 2. Inside it, add this line before the return, to record how many were sent:
#        sent.append(len(last_messages))
# 3. Build an agent with a checkpointer and middleware=[window_memory].
# 4. Use ask() to send: "Hi, I'm Marino", "I work at Google", "What is my name?".
# Name the last reply `answer`. Print `answer` and `sent`.
# GUESS FIRST: what three numbers will be in `sent`?
# ---------------------------------------------------------------------------
header("Exercise 6")
sent = []
print("TODO: Exercise 6: build a window memory.")


# ---------------------------------------------------------------------------
# Exercise 7: choose k
# The conversation is now: "Hi, I'm Marino", "I work at Google",
# "I use LangChain", "What is my name?".
# Work out ON PAPER the smallest k that still remembers the name.
# Then set k, send the four messages to a NEW agent, and check your answer.
# Name the last reply `answer`.
# ---------------------------------------------------------------------------
header("Exercise 7")
print("TODO: Exercise 7: find the smallest k that remembers.")


# ---------------------------------------------------------------------------
# Exercise 8: summary memory (source: 02_conversational_summary_memory.py)
# 1. Build summary = SummarizationMiddleware(model=summary_llm,
#    trigger=("messages", 4), keep=("messages", 2)).
# 2. Build an agent with a checkpointer and middleware=[summary].
# 3. Send: "Hi, I'm Marino", "I work at Google", "What is my name?".
# Name the last reply `answer`.
# 4. Get the saved messages with agent.get_state(...) and name them `messages`.
#    Print them. Where did "Hi, I'm Marino" go?
# 5. Now change the summary_llm reply to "The user works at Google." and run again.
#    What does that teach you about summaries? (Change it back before the check.)
# ---------------------------------------------------------------------------
header("Exercise 8")
summary_llm = FakeListChatModel(responses=["The user is Marino."])
print("TODO: Exercise 8: build a summary memory.")


# ---------------------------------------------------------------------------
# Exercise 9: entity memory, part 1: collect the facts
# Entity memory is a notebook: one line of facts per person, company or tool.
# 1. Build extract_chain = extract_prompt | extract_llm | StrOutputParser()
# 2. Write def save_entities(text): run the chain, then go through the reply line by
#    line. Split each line on ": " and store it: entities[name] = fact
# 3. Call save_entities("Hi, I'm Marino. I'm a data engineer at Google.")
# Print `entities`.
# Hints: reply.splitlines() gives the lines.
#        name, fact = line.split(": ", 1) splits at the first ": ".
# ---------------------------------------------------------------------------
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
print("TODO: Exercise 9: fill the `entities` notebook.")


# ---------------------------------------------------------------------------
# Exercise 10: entity memory, part 2: use the facts
# 1. Write entity_prompt(request) with @dynamic_prompt. It returns the system prompt:
#        f"Facts you know: {entities}"
# 2. Build an agent with middleware=[entity_prompt] and NO checkpointer.
# 3. Use ask() to send only "What is my name?" with thread_id="brand-new".
# Name the reply `answer`.
# GUESS FIRST: there is no chat history at all. Can it know your name?
# ---------------------------------------------------------------------------
header("Exercise 10")
print("TODO: Exercise 10: give the notebook to the agent.")
