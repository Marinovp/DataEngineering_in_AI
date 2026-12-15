"""Practice for source files 01–05.

From the chapter folder, run: python lessons/practice.py
Follow README.md: Exercises 1 -> 2 -> 3 -> 4 -> 6 -> optional API bonus.
Exercises 5 and 7 introduce extra concepts; save them for later.
Replace each TODO print with your code. An unfinished file can run successfully;
use the expected outputs and checks in README.md to assess your answers.
Only the commented-out API bonus makes a model call. Solutions: solutions.py.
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
# Print recipe.input_variables, then print the formatted prompt.
# Name your template `recipe`. Start with difficulty="simple", dish="soup", people=2.
# Expected: Give me a simple recipe for soup that serves 2 people.
# ---------------------------------------------------------------------------
header("Exercise 1")
recipe = """Give me a {difficulty} recipe for {dish} that serves {people} people."""
prompt = PromptTemplate.from_template(template=recipe)

print(prompt.format(difficulty="simple", dish="soup", people=2))

assert recipe.format(difficulty="simple", dish="soup", people=2) == (
    "Give me a simple recipe for soup that serves 2 people."
)


# ---------------------------------------------------------------------------
# Exercise 2 — Code reviewer (ChatPromptTemplate)
# System: you are a senior {language} developer who gives short, kind code reviews.
# Human:  the {code} to review.
# Use format_messages() with language="Python" and code="def add(a,b): return a+b"
# Name your template `reviewer`. Print each message's type and content.
# Expect a system instruction mentioning Python, followed by the supplied code.
# ---------------------------------------------------------------------------
header("Exercise 2")
reviewer = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "you are a senior {language} developer who gives short, kind code reviews.",
        ),
        ("human", "the {code} to review"),
    ]
)

message = reviewer.format_messages(language="python", code="def add(a,b): return a+b")
print(message)


# ---------------------------------------------------------------------------
# Exercise 3 — Fix the bug
# First read Stage 2 in README.md and complete Exercise 2.
# Run this file and look at the output. The {city} placeholder is NOT replaced. Why?
# Change the template so that the human message says "What should I visit in Paris?"
# (Same issue as 04_SystemVSHuman.py — see Stage 2 in README.md.)
# Hint: use ("human", "...") for a message that needs substitution.
# Name the repaired template `fixed`. Check it using the assert in README.md.
# ---------------------------------------------------------------------------
header("Exercise 3")
buggy = ChatPromptTemplate.from_messages(
    [
        SystemMessage(content="You are a travel guide."),
        HumanMessage(content="What should I visit in {city}?"),
    ]
)
print(buggy.format_messages(city="Paris"))
print("TODO: Exercise 3 — build `fixed` and explain why substitution now works.")


# ---------------------------------------------------------------------------
# Exercise 4 — Few-shot: English -> emoji
# Make 3 examples like {"word": "happy", "emoji": "😀"}
# prefix: "Translate each word into a single emoji."
# suffix: "Word: {input}\nEmoji:"
# Format it with input="pizza".
# Name your template `emoji_prompt`. Expect three answered examples and one
# unanswered Word: pizza / Emoji: pair. This exercise does not generate an emoji.
# ---------------------------------------------------------------------------
header("Exercise 4")
print("TODO: Exercise 4 — assemble examples and the unanswered input.")


# ---------------------------------------------------------------------------
# Exercise 5 — OPTIONAL LATER: Partial variables (beyond source files 01–05)
# Template: "You are a {role}. Explain {topic} in one sentence."
# Use .partial() to fix role="pirate", then format with topic="the internet".
# ---------------------------------------------------------------------------
header("Exercise 5 — optional later")
print("TODO (optional): pre-fill a role after finishing the main path.")


# ---------------------------------------------------------------------------
# Exercise 6 — Jinja2 shopping list
# Loop over `items` and print "1. apple - $1.2". If price > 5, add " (expensive!)".
# Hints: {% for %}, {{ loop.index }}, {% if item.price > 5 %} ... {% endif %}
# Name your template `shopping`. Get the loop working before adding the condition.
# Only cheese should have the expensive label. Checks are in README.md, Stage 4.
# ---------------------------------------------------------------------------
header("Exercise 6")
items = [
    {"name": "apple", "price": 1.2},
    {"name": "cheese", "price": 7.5},
    {"name": "bread", "price": 2.0},
]
print("TODO: Exercise 6 — render the list, then add the expensive label.")


# ---------------------------------------------------------------------------
# Exercise 7 — OPTIONAL LATER: Chat history (beyond source files 01–05)
# Build: system message -> MessagesPlaceholder("history") -> human "{question}"
# Format it with the history below and question="What's my name?"
# ---------------------------------------------------------------------------
header("Exercise 7 — optional later")
history = [
    HumanMessage(content="Hi, my name is Alex."),
    AIMessage(content="Nice to meet you, Alex!"),
]
print("TODO (optional): insert supplied history after finishing the main path.")


# ---------------------------------------------------------------------------
# Bonus — OPTIONAL: Call a real LLM (makes an external request using API credit)
# First complete Stage 5's local inspection in README.md.
# Take `reviewer` from Exercise 2, build `chain = reviewer | llm`, and invoke it.
# Pass the input values in a dictionary: chain.invoke({"language": ..., "code": ...}).
# ---------------------------------------------------------------------------
# from dotenv import load_dotenv
# from langchain_openai import ChatOpenAI
# load_dotenv()
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
# TODO
