# Prompt Templates in LangChain — Lesson

## Part 1 — Summary of what you've built so far

| File | Concept | Key class | Main idea |
|------|---------|-----------|-----------|
| `01_firstchain.py` | First chain | `ChatPromptTemplate` + `ChatOpenAI` | Build a prompt from `(role, text)` tuples, pipe it into an LLM with `prompt \| llm`, call `.invoke({...})`. |
| `02_prompt_template.py` | Basic string template | `PromptTemplate` | A string with `{placeholders}`; `.format(...)` fills them in. |
| `03_few_shot_prompt.py` | Few-shot prompting | `FewShotPromptTemplate` | Show the model examples (input → output) before the real question, so it copies the pattern. |
| `04_SystemVSHuman.py` | Message roles | `SystemMessage`, `HumanMessage` | *System* = how the model behaves; *Human* = what the user asks. |
| `05_Jinja.py` | Jinja2 templates | `PromptTemplate(..., template_format="jinja2")` | Use loops/ifs inside a prompt (`{% for %}`, `{{ var }}`). |

### The big picture

```
 variables (dict)  ──►  Prompt Template  ──►  prompt (text or messages)  ──►  LLM  ──►  response
 {"text": "Hi"}         "Translate {text}"     "Translate Hi"                  gpt-4o-mini
```

A prompt template is a **reusable recipe** for a prompt. You write the fixed part once
and plug in the changing parts (the variables) every time you call it.

---

## Part 2 — Core concepts

### 1. `PromptTemplate` → produces one **string**
Use it for plain text prompts.

```python
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate.from_template("Tell me a {adjective} joke about {subject}.")
prompt.input_variables          # ['adjective', 'subject']  ← LangChain finds them for you
prompt.format(adjective="dry", subject="SQL")
# 'Tell me a dry joke about SQL.'
```

### 2. `ChatPromptTemplate` → produces a **list of messages**
Chat models (GPT-4o, Claude, etc.) take messages with roles, not one string.

| Role | Tuple name | Purpose |
|------|-----------|---------|
| System | `"system"` | Personality, rules, task instructions |
| Human | `"human"` (or `"user"`) | The user's input |
| AI | `"ai"` (or `"assistant"`) | A previous model reply (for history / examples) |

```python
from langchain_core.prompts import ChatPromptTemplate

chat = ChatPromptTemplate.from_messages([
    ("system", "You translate from {src} to {dst}."),
    ("human", "{text}"),
])
chat.format_messages(src="English", dst="Spanish", text="Good morning")
```

### 3. `.format()` vs `.format_messages()` vs `.invoke()`

| Method | Returns | When to use |
|--------|---------|-------------|
| `.format(**kwargs)` | `str` | Look at the final text (debugging) |
| `.format_messages(**kwargs)` | `list[BaseMessage]` | Look at chat messages (debugging) |
| `.invoke({dict})` | `PromptValue` | Inside chains: `prompt \| llm` calls this for you |

Note that `.invoke()` takes **one dict**, while `.format()` takes **keyword args**.

### 4. Few-shot prompts
Give examples so the model learns the format/behaviour:
- `example_prompt` – how *one* example looks
- `examples` – the list of example dicts
- `prefix` – text before the examples (instructions)
- `suffix` – text after the examples (the real question, with a variable)

### 5. Template formats

| Format | Variable syntax | Logic? | Use when |
|--------|-----------------|--------|----------|
| `f-string` (default) | `{name}` | No | 95% of cases |
| `jinja2` | `{{ name }}` | Yes: `{% for %}`, `{% if %}`, `loop.index` | You need loops/conditions over lists |

> ⚠️ Only use `jinja2` with templates **you** wrote. Never build a Jinja template from
> untrusted user input — Jinja can execute code. Passing user input as a *variable* is fine.

### 6. Partial variables — pre-fill some values
```python
prompt = PromptTemplate.from_template("You are a {role}. Answer: {question}")
teacher = prompt.partial(role="patient math teacher")
teacher.format(question="What is 2+2?")
```
Useful when one value is fixed (or computed, e.g. today's date) and the rest change.

### 7. `MessagesPlaceholder` — slot in a whole list of messages
This is how chat history / memory is added to a prompt.
```python
from langchain_core.prompts import MessagesPlaceholder

chat = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])
```

---

## Part 3 — Common pitfalls (check your own code!)

1. **Message objects are NOT templates.**
   `SystemMessage(...)` / `HumanMessage(...)` are *finished* messages — their text is never
   formatted. Run `04_SystemVSHuman.py` and look closely at the `HumanMessage` content in
   the output. Is your `user_input` in there? 🤔
   *Hint:* compare how `01_firstchain.py` writes its human message with how `04` does it.
   (There's also a `HumanMessagePromptTemplate` class — worth looking up.)

2. **Literal curly braces in f-string templates** (e.g. JSON examples) must be doubled:
   `{{"name": "..."}}` — otherwise LangChain thinks it's a variable.

3. **Missing variables** raise a `KeyError`. Check `prompt.input_variables` to see what's required.

4. **Jinja whitespace**: the indentation inside your template string is sent to the model.
   Look at the output of `05_Jinja.py` — notice the extra spaces/blank lines? Harmless, but
   `textwrap.dedent()` or Jinja's `{%- -%}` can tidy it.

5. Small typos in `05_Jinja.py` to spot: `tickets%}` (missing space — still works),
   "Base on" → "Based on". The prompt text is what the model reads, so wording matters.

---

## Part 4 — Exercises

Open `practice.py` (in this folder). Each exercise has a `TODO`. None of them call the
OpenAI API, so they're free to run:

```bash
# from the "03 - Prompt Template using LangChain" folder
source ../langchains/bin/activate
python lessons/01_prompt_templates/practice.py
```

1. **Recipe generator** — `PromptTemplate` with 3 variables.
2. **Code reviewer** — `ChatPromptTemplate` with a system + human message.
3. **Fix the bug** — a chat template where the variable isn't filled in (same issue as `04`).
4. **Few-shot translator** — teach the model to translate English → emoji.
5. **Partial variables** — pre-fill a role.
6. **Jinja shopping list** — loop over items and use `{% if %}` to flag expensive ones.
7. **Chat history** — use `MessagesPlaceholder`.
8. **Bonus** — plug one of your templates into `ChatOpenAI` with `prompt | llm` (uses the API).

Try them yourself first; solutions are in `solutions.py`.

---

## Cheat sheet

```python
from langchain_core.prompts import (
    PromptTemplate,           # string prompt
    ChatPromptTemplate,       # list of chat messages
    FewShotPromptTemplate,    # examples + question
    MessagesPlaceholder,      # insert message lists (history)
)

PromptTemplate.from_template("... {x} ...")
PromptTemplate.from_template("... {{ x }} ...", template_format="jinja2")
ChatPromptTemplate.from_messages([("system", "..."), ("human", "{x}")])
prompt.input_variables        # what variables it needs
prompt.partial(x="fixed")     # pre-fill
prompt.format(x=1)            # -> str
prompt.format_messages(x=1)   # -> messages
chain = prompt | llm          # then chain.invoke({"x": 1})
```
