# Learning path: understand files 01–05

Start here if prompts and LangChain are new to you. This guide summarizes the five
source files, explains their connections, and gives you a practice order. You do
not need an API key for the main learning path.

## Before you begin

You only need enough Python to recognize strings, variables, lists, dictionaries,
imports, and function calls. For example, `{"subject": "SQL"}` is a dictionary:
`subject` is the key and `SQL` is its value. In `format(subject="SQL")`, you pass a
value using a named argument. If these are unfamiliar, practice them in ordinary
Python first; you do not need advanced Python or previous AI knowledge.

Terms we will use:

- **Language model / LLM:** a model that generates responses from input.
- **Prompt:** the instructions and information you give a model.
- **Template:** reusable text containing slots for changing values.
- **Placeholder:** a slot such as `{subject}` that will receive a value.
- **LangChain:** a Python library that helps assemble prompts and connect them to models.
- **API:** a way for your program to communicate with a service, such as a hosted model.

Keep this distinction in mind throughout:

```text
Template + your values -> prepared prompt -> model call -> generated response
                         local Python       API in file 01
```

Preparing a request does not answer it. For example, formatting `Tell me a joke`
prints that instruction; it does not produce a joke.

## Summary of the five files

| File | What the code actually does | What to remember |
| --- | --- | --- |
| [01_firstchain.py](../01_firstchain.py) | Builds translation messages, connects them to `ChatOpenAI`, sends a request, and prints the response text. | `prompt \| llm` connects prompt preparation to a model call. This file uses the API when run. |
| [02_prompt_template.py](../02_prompt_template.py) | Inserts `funny` and `programming` into a joke instruction, then prints the instruction. | A template separates reusable wording from changing values. No joke is generated. |
| [03_few_shot_prompt.py](../03_few_shot_prompt.py) | Assembles labeled sentiment examples followed by an unanswered review. | Few-shot prompting puts examples into the request. This script prints the request; it does not classify the review. |
| [04_SystemVSHuman.py](../04_SystemVSHuman.py) | Builds system and human message objects and prints them. Its `{user_input}` remains literal text. | Message roles and variable substitution are separate concepts. A finished message object is not a message template. |
| [05_Jinja.py](../05_Jinja.py) | Loops through ticket dictionaries to prepare one instruction containing their text and status. | Jinja lets a template repeat sections for a list. This script does not analyze the tickets. |

## Setup and how to use this guide

From the repository root, activate the existing environment and enter the chapter:

```bash
source langchains/bin/activate
cd "03 - Prompt Template using LangChain"
```

If you are setting up a fresh checkout, use this instead, from the repository root:

```bash
python3 -m venv langchains
source langchains/bin/activate
python -m pip install -r requirements.txt
cd "03 - Prompt Template using LangChain"
```

The examples were checked with Python 3.14, `langchain-core` 1.9.1, and Jinja2 3.1.6.
The repository requirements are unpinned, so a fresh installation may use different versions.

Practice and solutions are in this folder:

```bash
python lessons/practice.py
python lessons/solutions.py
```

Work on one exercise at a time. The practice file prints `TODO` for unfinished
exercises; that is a starting point, not evidence of completion. Checks are supplied
in this guide: `assert` means “stop and report an error if this condition is false.”
You can paste each check below your answer. You do not need to design your own tests.
Only open the matching section of the solutions after trying the exercise and its hint.

## Follow this order: 02 -> 04 -> 03 -> 05 -> 01

The filenames show the original sequence. This learning order starts with a small
local example and builds toward the complete model call. Take a break between stages
if the terms are still unfamiliar. The explanation checkpoints matter more than speed.

### Stage 1 — Fill in a template: file 02

**Goal:** explain fixed text versus placeholders and build a prompt with changing values.

Read and run:

```bash
python 02_prompt_template.py
```

Expected output:

```text
Tell me a funny joke about programming.
```

Read the code in three parts:

1. `template` holds text with two placeholders: `{adjective}` and `{subject}`.
2. `PromptTemplate.from_template(template)` creates an object that can fill those slots.
3. `.format(adjective="funny", subject="programming")` returns the completed string.

The default template format is named `f-string`, but you do not put Python's `f`
prefix on this string: LangChain fills the placeholders when you call `.format()`.

**Try a small change:** predict the output if `subject="SQL"`, then change only that
value and run it. Next, add `print(prompt.input_variables)` to see the required names.

**Practice:** complete Exercise 1 in `practice.py`. Use `difficulty="simple"`,
`dish="soup"`, and `people=2`. Expected text:

```text
Give me a simple recipe for soup that serves 2 people.
```

A check you can add, using `recipe` as the name of your template:

```python
assert recipe.format(difficulty="simple", dish="soup", people=2) == (
    "Give me a simple recipe for soup that serves 2 people."
)
```

**Before moving on, explain without looking:** Which part changes when you choose
another dish? Did the program cook up a recipe, or prepare an instruction asking for one?

### Stage 2 — Give messages roles: file 04

**Goal:** distinguish system instructions from a human request, then explain why the
original file does not replace its placeholder.

A chat prompt contains messages. Each message has a role and content:

- **System:** general instructions for the assistant, such as “You are a translator.”
- **Human:** the current request, such as “Translate this sentence.”

Start with this correct, complete example in a scratch Python file:

```python
from langchain_core.prompts import ChatPromptTemplate

chat = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful {subject} tutor."),
    ("human", "Explain {topic}."),
])
messages = chat.format_messages(subject="Python", topic="lists")
for message in messages:
    print(f"[{message.type}] {message.content}")
```

Each `("role", "text")` pair defines a message template. `.format_messages()` fills
its placeholders and returns a list of finished messages. Expected output:

```text
[system] You are a helpful Python tutor.
[human] Explain lists.
```

Now run the original:

```bash
python 04_SystemVSHuman.py
```

Its human message still contains `{user_input}`. This is an issue in the original
example, not a failure on your part: `HumanMessage(content="{user_input}")` creates a
finished message with those exact characters. It is not a template waiting for a value.
A fixed `SystemMessage` is fine when its content does not need substitution.

**Practice:** do Exercise 2, then Exercise 3. First build the correct pattern; then
use that understanding to repair the bug. In Exercise 3, call your repaired template
`fixed` and add:

```python
assert fixed.format_messages(city="Paris")[-1].content == (
    "What should I visit in Paris?"
)
```

`[-1]` selects the last message. `.content` reads its text.

**Before moving on, explain without looking:** What does the role control? Why does
the tuple version fill a placeholder while the `HumanMessage` version preserves it?

### Stage 3 — Include examples: file 03

**Goal:** identify the instructions, examples, and unanswered input in a few-shot prompt.

“Few-shot” means supplying a few examples of the desired input/output pattern.
These examples are included in the request; they do not retrain the model.

Read `03_few_shot_prompt.py` in this order:

1. `examples`: dictionaries containing a review and its label.
2. `example_prompt`: how to display one review/label pair.
3. `prefix`: instructions placed before the examples.
4. `suffix`: the new review followed by `Output:`, ready for an answer.
5. `example_separator`: text inserted between examples, here two newlines.

Run it:

```bash
python 03_few_shot_prompt.py
```

The printed prompt ends with:

```text
Input: This lecture was very informative and engaging.
Output:
```

That blank answer is expected: no model has been called. Also notice that the prefix
says “movie reviews,” although some examples discuss courses or food. As a small
improvement, change the task wording to “reviews” in your own practice copy.

**Practice:** complete Exercise 4. Your output should contain three answered examples
and end with an unanswered `Word: pizza` / `Emoji:` pair. Using the name `emoji_prompt`:

```python
rendered = emoji_prompt.format(input="pizza")
assert rendered.rstrip().endswith("Word: pizza\nEmoji:")
assert rendered.count("Word:") == 4  # three examples and one new word
```

**Before moving on, explain without looking:** Which examples have answers? Why is
the final answer blank? Does changing the examples change the model's stored training?

### Stage 4 — Repeat a section for a list: file 05

**Goal:** explain how a list of records becomes repeated text in one prompt.

File 02 replaced individual values. File 05 has several ticket dictionaries and
needs one section per ticket. Jinja is a template format that supports that repetition.

Only learn these three pieces first:

| Syntax | Meaning in file 05 |
| --- | --- |
| `{{ ticket.text }}` | Insert a ticket's text. For these dictionaries, Jinja can look up keys using dot notation. |
| `{% for ticket in tickets %}` ... `{% endfor %}` | Repeat the enclosed text for each ticket. |
| `{{ loop.index }}` | Insert the current item's number, starting at 1. |

Run it:

```bash
python 05_Jinja.py
```

Find four ticket sections and the new ticket near the end. Extra spaces come from
the multiline template. Focus on the included information before changing whitespace.

**Try a small change:** add a fifth ticket in a practice copy. Does the prompt still
say “last 4 tickets”? That wording is fixed text. Change it to “ticket history” so
it remains accurate when the list changes. “Base on” should also be “Based on.”

**Practice:** start Exercise 6 by printing all three items with their numbers and
prices. Once the loop works, add the condition. Jinja's
`{% if item.price > 5 %}` ... `{% endif %}` includes text only when that comparison is true.

Expected output, ignoring extra blank lines:

```text
Shopping list:
1. apple - $1.2
2. cheese - $7.5 (expensive!)
3. bread - $2.0
```

Using `shopping` as your template name, check:

```python
rendered = shopping.format(items=items)
assert "1. apple - $1.2" in rendered
assert "2. cheese - $7.5 (expensive!)" in rendered
assert "3. bread - $2.0" in rendered
assert rendered.count("(expensive!)") == 1
```

Use Jinja template text you control. Pass changing ticket text as values instead of
turning it into executable template source.

**Before moving on, explain without looking:** What differs between `{name}` and
`{{ name }}`? What repeats when another ticket is added? Did this script analyze anything?

### Stage 5 — Connect the pieces: return to file 01

**Goal:** trace values through a chat prompt into a model request and distinguish the
prepared messages from the generated answer.

Read `01_firstchain.py` first without running it:

1. `load_dotenv()` loads configuration from a `.env` file, including the API key.
2. `ChatPromptTemplate.from_messages(...)` defines the translation instructions and request.
3. `ChatOpenAI(...)` configures the model connection. It has not generated an answer yet.
4. `chain = prompt | llm` connects two stages: format the prompt, then send it to the model.
   Here `|` is LangChain's way of connecting those stages.
5. `chain.invoke({...})` runs the connected stages with the supplied dictionary values.
6. `response.content` contains the returned message's content; this example prints its text.

**Inspect locally first.** Copy only this snippet into a scratch file or Exercise 2's
practice area. It does not import or initialize the API client:

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "Translate from {input_language} to {output_language}."),
    ("human", "{text}"),
])
prepared = prompt.invoke({
    "input_language": "English",
    "output_language": "Spanish",
    "text": "Hello, how are you?",
})
for message in prepared.to_messages():
    print(f"[{message.type}] {message.content}")
```

Expected output:

```text
[system] Translate from English to Spanish.
[human] Hello, how are you?
```

`.invoke()` runs the object you call it on. On this prompt, it returns a **PromptValue**:
a container for prepared text or messages. `.to_messages()` reads those messages.
On `prompt | llm`, it also runs the model stage and returns the model's response.
Use a dictionary for inputs throughout this lesson. Single-variable templates can
also accept a direct value, but you do not need that shortcut yet.

**Optional API practice:** after you can explain the local output, run the original
`01_firstchain.py` or the bonus in `practice.py` with your configured API key. These
make an external API request and use API credit. The exact answer can vary; lower
temperature does not guarantee identical responses.

**Before moving on, explain without looking:** Which line actually sends the model
request? Why does the local snippet print English text instead of a Spanish translation?

## Make it stick: short reviews over the next week

Use this as a suggested schedule. Repeat a stage if you cannot explain it yet.
At each review, try from memory first, then consult the guide to correct your answer.

| When | What to do | How to check |
| --- | --- | --- |
| First session | Stages 1–2: format text, then build role-based messages. | Explain placeholders and repair Exercise 3. |
| Next day, before new material | Rebuild a two-variable template without copying. Then do Stage 3. | The string contains both supplied values; the few-shot prompt leaves the new answer blank. |
| Following session | Do Stage 4, then inspect the local example in Stage 5. | Add an item and see another numbered line; identify the prepared messages. |
| Three days later | Close the files and draw the sequence from values to response. Explain all five source files in one sentence each. | Compare your explanations with the summary table. Revisit the step you missed. |
| One week later | Complete the small independent task below without copying. | Use its checklist, then explain your choices aloud. |

### Independent task: prepare a pipeline-help request

A pipeline is a sequence of data-processing steps. You are preparing a request for
help with a failed pipeline; you do not need to solve the failure yourself.

Build a chat template with:

- A system message: `You help explain data pipeline failures in plain language.`
- A human message with placeholders for `pipeline_name` and `error`.

Use `pipeline_name="daily_orders"` and `error="Missing column: customer_id"`.
Print the completed messages. Do not call a model.

You are done when:

- There is a system message followed by a human message.
- The human message contains the pipeline name and error you supplied.
- Changing the pipeline name changes the output without editing the template text.
- You can explain why this prepares a request but does not diagnose the failure.

Optional extension: use Jinja to include a list of previous error records. Add this
only after the basic task works.

## Quick self-check answers — open after attempting the questions

<details>
<summary>Compare your explanations</summary>

- **02:** `.format()` replaces named placeholders and returns text. It does not call a model.
- **04:** Roles identify the purpose of each message. Tuple message templates support
  substitution; a `HumanMessage` already holds finished content.
- **03:** Examples supply answered patterns in the prompt. The new input is unanswered
  because this script only assembles text. The examples do not update model weights.
- **05:** `{name}` belongs to the default format; `{{ name }}` inserts a value in Jinja.
  The loop body repeats for each supplied ticket. The script prepares an analysis request.
- **01:** `chain.invoke(...)` runs the prompt and model stages. The local prompt-only
  snippet has no model stage, so it cannot generate the translation.

</details>

## Reference after the first pass

| Operation | Result | Does it call a model by itself? |
| --- | --- | --- |
| `prompt.input_variables` | Names of required values | No |
| `prompt.format(...)` | A string | No |
| `chat.format_messages(...)` | A list of messages | No |
| `prompt.invoke({...})` | A `PromptValue` holding prepared text or messages | No |
| `(prompt \| llm).invoke({...})` | The model's response | Yes, for the API model in file 01 |

Common issues to recognize once the basics feel comfortable:

- The default format needs doubled literal braces for JSON, such as `{{"name": "Alex"}}`.
- Missing required inputs passed to prompt `.invoke()` raise `KeyError`. Jinja's
  `.format()` can instead render missing values as empty text, so inspect the result.
- Supplying a placeholder name does not make a finished `HumanMessage` into a template.

Exercises 5 (partial variables) and 7 (chat history) are optional extensions beyond
files 01–05. A partial pre-fills a value. A `MessagesPlaceholder` inserts a supplied
list of messages; your application still has to store and supply that history.
Save both until you can complete the independent task.

API details: [chat templates](https://reference.langchain.com/python/langchain-core/prompts/chat/ChatPromptTemplate)
and [message placeholders](https://reference.langchain.com/python/langchain-core/prompts/chat/MessagesPlaceholder).
