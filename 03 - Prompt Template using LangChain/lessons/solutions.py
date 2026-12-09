"""Solutions for practice.py — try the exercises yourself first!

Main learning order: 1 -> 2 -> 3 -> 4 -> 6. Exercises 5 and 7 are later extensions.
From the chapter folder: python lessons/solutions.py. No API calls run by default.
"""

from langchain_core.prompts import (
    ChatPromptTemplate,
    FewShotPromptTemplate,
    MessagesPlaceholder,
    PromptTemplate,
)
from langchain_core.messages import AIMessage, HumanMessage


def header(title):
    print(f"\n{'=' * 10} {title} {'=' * 10}")


# Exercise 1
# The words stay fixed; .format() supplies values for the three named slots.
# This produces an instruction asking for a recipe, not a generated recipe.
header("Exercise 1")
recipe = PromptTemplate.from_template(
    "Give me a {difficulty} recipe for {dish} that serves {people} people."
)
print(recipe.input_variables)
print(recipe.format(difficulty="simple", dish="soup", people=2))

# Exercise 2
# Each tuple is a message template. Formatting produces finished messages whose
# roles separate general instructions from the particular code being reviewed.
header("Exercise 2")
reviewer = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a senior {language} developer who gives short, kind code reviews."),
        ("human", "Please review this code:\n{code}"),
    ]
)
for msg in reviewer.format_messages(language="Python", code="def add(a,b): return a+b"):
    print(f"[{msg.type}] {msg.content}")

# Exercise 3 — use (role, text) tuples: those are templates; Message objects are not.
# Passing city="Paris" cannot substitute text inside an existing HumanMessage.
# The tuple below creates a template that actually uses the supplied city value.
header("Exercise 3")
fixed = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a travel guide."),
        ("human", "What should I visit in {city}?"),
    ]
)
print(fixed.format_messages(city="Paris"))

# Exercise 4
# example_prompt formats one answered example. FewShotPromptTemplate joins those
# examples with the instructions and the final unanswered input. No model runs.
header("Exercise 4")
examples = [
    {"word": "happy", "emoji": "😀"},
    {"word": "fire", "emoji": "🔥"},
    {"word": "cat", "emoji": "🐱"},
]
emoji_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=PromptTemplate.from_template("Word: {word}\nEmoji: {emoji}"),
    prefix="Translate each word into a single emoji.",
    suffix="Word: {input}\nEmoji:",
    input_variables=["input"],
    example_separator="\n\n",
)
print(emoji_prompt.format(input="pizza"))

# Exercise 5 — optional later, beyond source files 01–05
# .partial() supplies the role ahead of time; only topic remains to be supplied.
header("Exercise 5 — optional later")
base = PromptTemplate.from_template("You are a {role}. Explain {topic} in one sentence.")
pirate = base.partial(role="pirate")
print(pirate.input_variables)  # only ['topic'] is left
print(pirate.format(topic="the internet"))

# Exercise 6 — {%- ... %} trims whitespace so the output is tidy
# Start with an ordinary {% for ... %} loop if whitespace trimming is unfamiliar.
# The loop renders each dictionary; the condition adds text only for price > 5.
header("Exercise 6")
items = [
    {"name": "apple", "price": 1.2},
    {"name": "cheese", "price": 7.5},
    {"name": "bread", "price": 2.0},
]
shopping = PromptTemplate.from_template(
    "Shopping list:\n"
    "{%- for item in items %}\n"
    "{{ loop.index }}. {{ item.name }} - ${{ item.price }}"
    "{% if item.price > 5 %} (expensive!){% endif %}"
    "{%- endfor %}",
    template_format="jinja2",
)
print(shopping.format(items=items))

# Exercise 7 — optional later, beyond source files 01–05
# The placeholder inserts the history we pass in. It does not store past turns.
header("Exercise 7 — optional later")
history = [
    HumanMessage(content="Hi, my name is Alex."),
    AIMessage(content="Nice to meet you, Alex!"),
]
chat = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a friendly assistant. Use the supplied conversation history."),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)
for msg in chat.format_messages(history=history, question="What's my name?"):
    print(f"[{msg.type}] {msg.content}")

# Bonus (uncomment to call the API)
# from dotenv import load_dotenv
# from langchain_openai import ChatOpenAI
# load_dotenv()
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)
# chain = reviewer | llm
# print(chain.invoke({"language": "Python", "code": "def add(a,b): return a+b"}).content)
