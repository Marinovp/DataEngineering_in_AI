"""Prompt Template practice — fill in each TODO, then run from the "03 - Prompt Template using LangChain" folder:  python lessons/01_prompt_templates/practice.py
No API calls here (except the optional bonus), so it's free to run as many times as you like.
Read README.md (in this folder) first. Solutions: solutions.py
"""

from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotPromptTemplate,
    MessagesPlaceholder,
    PromptTemplate,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage


def header(title):
    print(f"\n{'=' * 10} {title} {'=' * 10}")


# ---------------------------------------------------------------------------
# Exercise 1 — Recipe generator (PromptTemplate)
# Create a template: "Give me a {difficulty} recipe for {dish} that serves {people} people."
# Print prompt.input_variables, then print the formatted prompt.
# ---------------------------------------------------------------------------
header("Exercise 1")
# TODO


# ---------------------------------------------------------------------------
# Exercise 2 — Code reviewer (ChatPromptTemplate)
# System: you are a senior {language} developer who gives short, kind code reviews.
# Human:  the {code} to review.
# Use format_messages() with language="Python" and code="def add(a,b): return a+b"
# ---------------------------------------------------------------------------
header("Exercise 2")
# TODO


# ---------------------------------------------------------------------------
# Exercise 3 — Fix the bug
# Run this file and look at the output. The {city} placeholder is NOT replaced. Why?
# Change the template so that the human message says "What should I visit in Paris?"
# (Hint: same issue as 04_SystemVSHuman.py — see "Common pitfalls" in the lesson.)
# ---------------------------------------------------------------------------
header("Exercise 3")
buggy = ChatPromptTemplate.from_messages(
    [
        SystemMessage(content="You are a travel guide."),
        HumanMessage(content="What should I visit in {city}?"),
    ]
)
print(buggy.format_messages(city="Paris"))


# ---------------------------------------------------------------------------
# Exercise 4 — Few-shot: English -> emoji
# Make at least 3 examples like {"word": "happy", "emoji": "😀"}
# prefix: "Translate each word into a single emoji."
# suffix: "Word: {input}\nEmoji:"
# Format it with input="pizza".
# ---------------------------------------------------------------------------
header("Exercise 4")
# TODO


# ---------------------------------------------------------------------------
# Exercise 5 — Partial variables
# Template: "You are a {role}. Explain {topic} in one sentence."
# Use .partial() to fix role="pirate", then format with topic="the internet".
# ---------------------------------------------------------------------------
header("Exercise 5")
# TODO


# ---------------------------------------------------------------------------
# Exercise 6 — Jinja2 shopping list
# Loop over `items` and print "1. apple - $1.2". If price > 5, add " (expensive!)".
# Hints: {% for %}, {{ loop.index }}, {% if item.price > 5 %} ... {% endif %}
# ---------------------------------------------------------------------------
header("Exercise 6")
items = [
    {"name": "apple", "price": 1.2},
    {"name": "cheese", "price": 7.5},
    {"name": "bread", "price": 2.0},
]
# TODO


# ---------------------------------------------------------------------------
# Exercise 7 — Chat history with MessagesPlaceholder
# Build: system message -> MessagesPlaceholder("history") -> human "{question}"
# Format it with the history below and question="What's my name?"
# ---------------------------------------------------------------------------
header("Exercise 7")
history = [
    HumanMessage(content="Hi, my name is Alex."),
    AIMessage(content="Nice to meet you, Alex!"),
]
# TODO


# ---------------------------------------------------------------------------
# Bonus — Call a real LLM (costs a tiny bit of API credit)
# Take your template from Exercise 2, build `chain = prompt | llm`, and invoke it.
# Remember: chain.invoke() takes ONE dict, not keyword args.
# ---------------------------------------------------------------------------
# from dotenv import load_dotenv
# from langchain_openai import ChatOpenAI
# load_dotenv()
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
# TODO
