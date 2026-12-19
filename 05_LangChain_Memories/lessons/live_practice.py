"""Live practice: the same memory ideas with your real Azure model.

From the chapter folder, run: python lessons/live_practice.py
Every run calls the API and uses a little credit. Do practice.py first.
Replace each TODO print with your code. Solutions: live_solutions.py.

The wording changes from run to run, so look at the pattern, not the exact text.
"""

from langchain.agents import create_agent
from langchain.agents.middleware import (
    SummarizationMiddleware,
    dynamic_prompt,
    wrap_model_call,
)
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langgraph.checkpoint.memory import InMemorySaver

from common.llm_setup import get_llm

llm = get_llm()
rules = "Answer in one short sentence."

# The same conversation is used in Live 1, 2 and 3. The fact comes first and the
# question about it comes last.
chat = [
    "My lucky number is 47.",
    "What is a Python list?",
    "What is a Python dict?",
    "What is a Python set?",
    "What is my lucky number?",
]


def run_chat(agent):
    """Send every message in `chat`. Print the tokens sent and the reply."""
    config = {"configurable": {"thread_id": "demo"}}
    for text in chat:
        response = agent.invoke({"messages": text}, config=config)
        reply = response["messages"][-1]
        print(f"{reply.usage_metadata['input_tokens']} tokens | {text} -> {reply.content}")
    return response


# ---------------------------------------------------------------------------
# Live 1: buffer memory
# Build an agent with system_prompt=rules and a checkpointer.
# Run: response = run_chat(agent)
# GUESS FIRST: will the token count stay the same, or grow?
# ---------------------------------------------------------------------------
print("\n===== Live 1: buffer =====")
print("TODO: Live 1")


# ---------------------------------------------------------------------------
# Live 2: window memory
# Write window_memory with k = 1 and run the same chat with a new agent.
# GUESS FIRST: what happens to the tokens? What happens to the lucky number?
# ---------------------------------------------------------------------------
print("\n===== Live 2: window =====")
print("TODO: Live 2")


# ---------------------------------------------------------------------------
# Live 3: summary memory
# Use SummarizationMiddleware with model=llm, trigger=("messages", 4) and
# keep=("messages", 2). Run the same chat with a new agent.
# Then print response["messages"][0].content to read the real summary.
# Is 47 in it? Run it two or three times: the summary changes.
# Then add summary_prompt=fact_prompt to the middleware and compare.
# ---------------------------------------------------------------------------
print("\n===== Live 3: summary =====")
fact_prompt = (
    "Summarise this conversation in two sentences. "
    "Always keep every personal fact about the user.\n{messages}"
)
print("TODO: Live 3")


# ---------------------------------------------------------------------------
# Live 4: entity memory
# 1. Build extract_chain from this prompt and your llm.
# 2. Write save_entities(text), as in Exercise 9. Pass both entities and text.
#    A real model may add an extra line, so only split lines where ": " in line.
# 3. Write entity_prompt with @dynamic_prompt, and an agent with NO checkpointer.
# 4. Save these two messages:
#       "Hi, I'm Marino and I'm a data engineer."
#       "I work at Google."
# 5. Print entities, then ask the agent: "What is my name, and where do I work?"
# ---------------------------------------------------------------------------
print("\n===== Live 4: entity =====")
entities = {}
extract_prompt = PromptTemplate.from_template(
    "Update the known facts using the new message from the user.\n"
    "Known facts: {entities}\n"
    "New message: {text}\n"
    "List every person, company or tool, one per line, as name: facts\n"
    "Keep the old facts that are still true. Return only the list."
)
print("TODO: Live 4")
