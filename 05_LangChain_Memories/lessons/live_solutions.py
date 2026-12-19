"""Solutions for live_practice.py: try the exercises yourself first!

From the chapter folder, run: python lessons/live_solutions.py
Every run calls the API and uses a little credit.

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


print("\n===== Live 1: buffer =====")
# Every message is sent again each time, so the token count grows.
agent = create_agent(model=llm, system_prompt=rules, checkpointer=InMemorySaver())
response = run_chat(agent)


print("\n===== Live 2: window =====")
# The token count stops growing, but the lucky number falls out of the window.
k = 1


@wrap_model_call
def window_memory(request, handler):
    last_messages = request.messages[-(2 * k + 1) :]
    return handler(request.override(messages=last_messages))


agent = create_agent(
    model=llm,
    system_prompt=rules,
    checkpointer=InMemorySaver(),
    middleware=[window_memory],
)
response = run_chat(agent)


print("\n===== Live 3: summary =====")
# The first saved message is now the summary, written by the model.
# Without summary_prompt, the default summary often drops the lucky number.
fact_prompt = (
    "Summarise this conversation in two sentences. "
    "Always keep every personal fact about the user.\n{messages}"
)
summary = SummarizationMiddleware(
    model=llm,
    trigger=("messages", 4),
    keep=("messages", 2),
    summary_prompt=fact_prompt,
)
agent = create_agent(
    model=llm,
    system_prompt=rules,
    checkpointer=InMemorySaver(),
    middleware=[summary],
)
response = run_chat(agent)
print("--- the summary ---")
print(response["messages"][0].content)


print("\n===== Live 4: entity =====")
entities = {}
extract_prompt = PromptTemplate.from_template(
    "Update the known facts using the new message from the user.\n"
    "Known facts: {entities}\n"
    "New message: {text}\n"
    "List every person, company or tool, one per line, as name: facts\n"
    "Keep the old facts that are still true. Return only the list."
)
extract_chain = extract_prompt | llm | StrOutputParser()


def save_entities(text):
    reply = extract_chain.invoke({"entities": entities, "text": text})
    for line in reply.splitlines():
        if ": " in line:
            name, fact = line.split(": ", 1)
            entities[name] = fact


@dynamic_prompt
def entity_prompt(request):
    return f"{rules} Facts you know about the user: {entities}"


# No checkpointer: everything the agent knows comes from the notebook.
agent = create_agent(model=llm, middleware=[entity_prompt])

save_entities("Hi, I'm Marino and I'm a data engineer.")
save_entities("I work at Google.")
print(entities)

response = agent.invoke({"messages": "What is my name, and where do I work?"})
print(response["messages"][-1].content)
