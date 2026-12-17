# Learning path: LLM chains with LangChain (files 01–05)

This guide reviews what the source files in this chapter do, explains how they
connect, and gives you a practice order. Chapter 03 taught you how to *prepare* a
prompt. This chapter is about *running* it: connecting a prompt to a model, and
then connecting chains to each other.

All practice exercises run offline, for free. You only need an API key for the
source files and the optional bonus.

## Before you begin

You should be comfortable with chapter 03: `PromptTemplate`, placeholders such as
`{product}`, and the idea that a prepared prompt is not an answer.

New terms in this chapter:

- **Chain:** steps joined so that each step's output becomes the next step's input.
- **Pipe `|`:** the LangChain operator that joins steps into a chain.
- **Output parser:** a step that turns the model's reply into something simpler,
  such as a plain string.
- **Sequential chain:** two or more chains run one after another, where chain 2
  uses the answer from chain 1.
- **Router:** a chain that decides *which* chain should handle a question.
- **Fake model (`FakeListChatModel`):** a pretend model that replies with text you
  give it. The exercises use it so you can practise without the API and get the
  same answer every time.

The one picture to keep in mind:

```text
{"product": "socks"} -> prompt -> llm -> StrOutputParser() -> "SockPop"
     your input         fill in   ask     pull out the text    a plain str
```

## Old LangChain vs. new LangChain

The course video uses classes that were **removed in LangChain 1.0**. You have
LangChain 1.5, so the video's code fails on import. Here is the translation:

| Video (old) | What you use now (LangChain 1.x) |
| --- | --- |
| `from langchain.prompts import PromptTemplate` | `from langchain_core.prompts import PromptTemplate` |
| `AzureChatOpenAI(azure_deployment=..., api_version=...)` | `ChatOpenAI(model=..., base_url=...)` with Azure's `/openai/v1` endpoint |
| `LLMChain(llm=llm, prompt=prompt)` | `prompt \| llm \| StrOutputParser()` |
| `chain.run("socks")` | `chain.invoke({"product": "socks"})` |
| `SimpleSequentialChain(chains=[a, b])` | `{"company_name": a} \| b` |
| `RouterChain` / `MultiPromptChain` | a classifier chain plus an ordinary Python `if` |

The old classes still exist in a separate legacy package, `langchain-classic`,
but they are deprecated. Learn the new way.

## Summary of the source files

| File | What the code does | What to remember |
| --- | --- | --- |
| [01_Local_Simple_LLMChain.py](../01_Local_Simple_LLMChain.py) | Asks OpenAI's `gpt-4o-mini` for a company name and prints it. | The basic chain: `prompt \| llm \| StrOutputParser()`. Uses `OPENAI_API_KEY`. |
| [01_Azure_Simple_LLMChain.py](../01_Azure_Simple_LLMChain.py) | The same chain against your Azure model, with settings read from `.env`. The old video code is kept in comments. | Only the `llm` line changes between providers. `invoke` takes a dict with one key per placeholder. |
| [02_Simple_Sequential_Chain.py](../02_Simple_Sequential_Chain.py) | Chain 1 invents a company name; chain 2 writes a catchphrase for it. | The dict `{"company_name": name_chain}` passes chain 1's answer into chain 2's placeholder. |
| [03_Simple_Router_Chain.py](../03_Simple_Router_Chain.py) | A Jinja prompt lists the subjects; the model picks one for the question (`maths`). | A router is just a chain whose answer is a *decision*. `.partial()` fills the subject list in advance. |
| [04_Complex_Simple_Router_Chain.py](../04_Complex_Simple_Router_Chain.py) | At the moment almost identical to 03: it classifies, but doesn't route yet. | The missing step is to *use* the decision to run a subject chain. Exercise 7 practises it. |
| [05_complex_routing_chain.py](../05_complex_routing_chain.py) | A full router: classifies into physics, math or biology, asks a stricter fallback prompt if the answer is unclear, then runs the matching subject chain from a dict. | `partial_variables` works without Jinja. A dict of chains replaces a long `if/else`. A fallback keeps a messy reply from breaking the router. |

Small issues in the source files, worth fixing as you review:

- **01_Local, line 2:** `import dotenv` is unused (line 3 already imports `load_dotenv`).
- **02, line 18:** `"...{product}?" "Return only the name"` has no space between the
  two strings, so the model sees `?Return`. Exercise 4 covers this.

## Setup and how to use this guide

From the repository root:

```bash
source langchains/bin/activate
cd "04 - LLMChains using LangChain"
```

Practice and solutions:

```bash
python lessons/practice.py
python lessons/solutions.py
```

The examples were checked with Python 3.14, `langchain-core` 1.9.1 and
`langchain-openai` 1.8.7.

Work on one exercise at a time. Replace each `TODO` print with your code, then paste
the exercise's check from this guide below your answer. `assert` means "stop with an
error if this is false", so no output means the check passed. Open `solutions.py`
only after trying.

## Stage 1: Your first chain (file 01_Local)

**Goal:** explain what each of the three pipe steps does.

Read [01_Local_Simple_LLMChain.py](../01_Local_Simple_LLMChain.py):

1. `load_dotenv()` loads your API key from `.env`.
2. `ChatOpenAI(...)` sets up the model connection. Nothing has been sent yet.
3. `PromptTemplate.from_template(...)` is the reusable prompt with a `{product}` slot.
4. `chain = prompt | llm | StrOutputParser()` joins three steps. Still nothing sent.
5. `chain.invoke({"product": "colorful socks"})` runs all three steps. **This is the
   line that calls the model.**

What flows between the steps:

| Step | Receives | Returns |
| --- | --- | --- |
| `prompt` | `{"product": "colorful socks"}` | the filled-in prompt |
| `llm` | the filled-in prompt | an `AIMessage` (the reply plus extra details) |
| `StrOutputParser()` | the `AIMessage` | just the text, as a `str` |

**Practice:** Exercises 1 and 2. Checks:

```python
# Exercise 1
assert result == "Crumb & Co"

# Exercise 2
assert type(message).__name__ == "AIMessage"
assert message.content == "Crumb & Co"
```

**Before moving on, explain without looking:** Which line sends the request? What
would you get back if you removed `StrOutputParser()`?

## Stage 2: Same chain, different provider (file 01_Azure)

**Goal:** see that switching providers changes only the `llm`, and translate old
`LLMChain` code into the new style.

Compare [01_Azure_Simple_LLMChain.py](../01_Azure_Simple_LLMChain.py) with 01_Local.
Only the `llm` changed:

```python
llm = ChatOpenAI(
    model=os.getenv("AZURE_DEPLOYMENT_NAME"),       # your Azure deployment name
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),    # ends in /openai/v1
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
)
```

Your Azure endpoint ends in `/openai/v1`, which accepts the standard OpenAI request
format. That's why the plain `ChatOpenAI` class works with it, and why you don't
need the `AzureChatOpenAI` and `api_version` from the video.

Two things learned the hard way in this file:

- `load_dotenv()` must be **called**, not just imported, or `os.getenv()` returns
  `None`.
- The variable name in `.env` must match the name in `os.getenv("...")` exactly.

The prompt has two placeholders, `{style}` and `{product}`, so `invoke` needs a
dict with both keys. The old `chain.run("socks")` guessed which placeholder a bare
string was for; `invoke` always makes you name them.

**Practice:** Exercise 3. Check:

```python
assert "Heritage Hosiery" in result
```

**Before moving on, explain without looking:** If you switched back to OpenAI,
which lines would change? Why does `invoke` take a dict?

## Stage 3: Chain two chains together (file 02)

**Goal:** explain how chain 1's answer gets into chain 2's placeholder.

Read [02_Simple_Sequential_Chain.py](../02_Simple_Sequential_Chain.py). There are
two ordinary chains:

- `name_chain`: `{product}` → company name
- `catchphrase_chain`: `{company_name}` → catchphrase

The key line is:

```python
overall_chain = {"company_name": name_chain} | catchphrase_chain
```

Follow one run step by step:

```text
{"product": "eco-friendly water bottles"}
  │
  ▼  {"company_name": name_chain}   runs name_chain, puts its answer under "company_name"
{"company_name": "PureSip"}
  │
  ▼  catchphrase_chain              its prompt needs {company_name}, and it gets it
"Taste the purity in every sip."
```

A dict inside a chain runs each of its values on the input and returns a new dict
with the same keys. The key name must match the next prompt's placeholder.

**Why "Return only the name" matters:** chain 1's whole reply is inserted into
chain 2's prompt. If chain 1 chats ("Here are some ideas: …"), all of that text
lands inside chain 2. When another step uses the output, ask for exactly what you
need.

**Practice:** Exercise 4 (the missing-space bug), then Exercise 5. Checks:

```python
# Exercise 4
assert fixed.format(product="tea") == (
    "What is a good name for a company that makes tea? Return only the name."
)

# Exercise 5
assert result == "Taste the purity in every sip."
```

**Before moving on, explain without looking:** What would break if the dict key
were `"name"` instead of `"company_name"`? Why do Python's `"a" "b"` strings need a
space inside them?

## Stage 4: Let the model decide (file 03)

**Goal:** explain how a router prompt is built and what the router chain returns.

Read [03_Simple_Router_Chain.py](../03_Simple_Router_Chain.py):

1. `destination` is a list of `(name, description)` subjects.
2. The template uses **Jinja2** (from chapter 03, Stage 4) to loop over that list:
   - `{% for subject in subjects %} ... {% endfor %}` repeats one line per subject.
   - `{{subject[0]}}` is the name; `{{subject[1]}}` is the description.
3. `.partial(subjects=destination)` fills in `subjects` now, so later you only pass
   the question.
4. `router_chain = router_prompt | llm | StrOutputParser()` is the same three-step
   chain as Stage 1.
5. The answer is a **subject name**, not an answer to the question.

Expected output (it calls your Azure model):

```text
question: What is a five x nine
router decide: maths
```

The Jinja trap from this file: in a `jinja2` template, variables need **double**
braces. `{input}` is passed through as literal text, so the model never sees the
question. Use `{{input}}`.

**Practice:** Exercise 6. Check:

```python
text = router_prompt.invoke({"input": "What is 5 x 9?"}).to_string()
assert "question: What is 5 x 9?" in text
```

**Before moving on, explain without looking:** What does `.partial()` save you from
doing? Why did `{input}` appear literally in the prompt?

## Stage 5: Act on the decision (file 04)

**Goal:** finish a router: classify the question, then run the matching chain.

[04_Complex_Simple_Router_Chain.py](../04_Complex_Simple_Router_Chain.py)
classifies the question, but nothing uses the decision yet. A router has two steps:

1. **Classify:** the router chain from Stage 4 returns `"maths"`.
2. **Route:** an ordinary Python `if` picks which chain answers.

```text
"What is 5 x 9?" -> classifier_chain -> "maths" -> if/else -> maths_chain -> "45"
```

Each subject chain is a normal `prompt | llm | StrOutputParser()` with its own
instructions, such as "You are a maths teacher."

Two details:

- Models may reply `"Maths"` or `"maths\n"`. Use `.strip().lower()` before comparing,
  so `"Maths\n"` becomes `"maths"`.
- The comparison string must match your option names exactly: `"maths"`, not `"math"`.

**Practice:** Exercise 7. Check:

```python
assert route("What is 5 x 9?") == "45"
```

Note: each `FakeListChatModel` cycles through its `responses`. If you call `route`
several times with different questions, the fakes keep giving the same canned
replies. That's expected; they are not really reading the question.

When it works, add the same routing to file 04 using your real Azure `llm`, and add
a `biology_chain` for your third subject.

**Before moving on, explain without looking:** What are the two steps of a router?
What happens to a question the classifier labels `"history"`?

## Stage 6: A router that doesn't break (file 05)

**Goal:** build a router that handles three subjects and survives a messy reply.

[05_complex_routing_chain.py](../05_complex_routing_chain.py) adds three ideas to
Stage 5.

**1. `partial_variables` instead of Jinja.** File 03 used a Jinja loop to list the
subjects. File 05 uses an ordinary `{placeholder}` template and fills the
descriptions when it builds the prompt:

```python
router_prompt = PromptTemplate(
    template=router_template,
    input_variables=["input"],             # what you pass to invoke
    partial_variables={"math_desc": ...},  # filled in now
)
```

This does the same job as `.partial()` from Stage 4.

**2. A dict of chains instead of `if/else`.** The cleaned subject name is used as a
dictionary key, so a single line picks the chain:

```python
destination_chains = {"physics": physics_chain, "math": math_chain, "biology": biology_chain}
destination_chains[subject].invoke({"input": question})
```

Adding a fourth subject then means adding one dict entry, not another `elif`.

**3. A fallback.** `chains["subject: biology"]` raises a `KeyError`, because that
whole string isn't a key. File 05 guards against this in two ways:

- It checks whether the subject word is **in** the reply (`"biology" in reply`), not
  whether the reply equals it, so `"Biology."` still matches.
- If no subject matches, it asks a second, stricter prompt. If that fails too, it
  uses `"physics"`.

```text
question -> classifier -> match? --yes--> chains[subject]
                            │ no
                            ▼
                       fallback -> match? --yes--> chains[subject]
                                     │ no
                                     ▼
                                 "physics"
```

**Practice:** Exercises 8, 9 and 10. Checks:

```python
# Exercise 8
text = subject_prompt.invoke({"input": "What is DNA?"}).to_string()
assert "- math: algebra, geometry, statistics" in text
assert "Question: What is DNA?" in text

# Exercise 9
assert route("What do mitochondria do?") == "They make energy for the cell."

# Exercise 10
assert match_subject("Hmm, maybe chemistry?") is None
assert match_subject("Biology.") == "biology"
assert smart_route("What do mitochondria do?") == "They make energy for the cell."
```

**Before moving on, explain without looking:** What would happen in Exercise 9 if
the classifier replied `"history"`? Why does Exercise 10 use `in` instead of `==`?
When does the `"physics"` default actually run?

**Review questions on file 05.** Answer these by reading
[05_complex_routing_chain.py](../05_complex_routing_chain.py):

1. Line 94 checks `"math" in destination or "mathematics" in destination`. Can the
   second check ever be true when the first is false? What about line 96?
2. `smart_router` checks physics first. Which subject would the reply
   `"biophysics"` get? What about `"mathematical biology"`?
3. `test_router` (lines 121–151) runs ten questions and prints each decision.
   Why is it useful to print the router's decision separately from the answer?

## Make it stick: short reviews over the next week

Try from memory first, then check the guide.

| When | What to do | How to check |
| --- | --- | --- |
| First session | Stages 1–2 and Exercises 1–3. | Explain the three pipe steps aloud. |
| Next day | Rebuild Exercise 1 without looking, then do Stage 3. | Draw the dict step from Stage 3 on paper. |
| Following session | Stages 4–5. Then add routing to file 04 with your real model. | File 04 prints both the decision and an answer. |
| Two days later | Stage 6 and Exercises 8–10. Then run file 05 with a question that fits no subject. | Draw the fallback diagram from memory. |
| Three days later | Close everything and write the old → new table from memory. | Compare with "Old LangChain vs. new LangChain". |
| One week later | Do the independent task below without copying. | Use its checklist. |

### Independent task: route a pipeline error

Build a small router for data-pipeline errors, first with fake models, then with
your real Azure `llm`.

1. A classifier chain sorts an error message into `data`, `code` or `infra`.
2. Three chains each explain the error from that angle, e.g. "You are a data quality
   expert. Explain this error in plain language: {error}".
3. A `route(error)` function picks the chain.

Test with: `"Missing column: customer_id"` (data), `"NameError: name 'df' is not
defined"` (code), `"Connection timed out to warehouse"` (infra).

You are done when:

- Each test error reaches the chain you expected (print the decision).
- The classifier's reply is cleaned with `.strip().lower()` before comparing.
- An unexpected label still gets an answer through your `else`.
- You can explain which line calls the model in each step.

## Quick self-check answers: open after attempting the questions

<details>
<summary>Compare your explanations</summary>

- **Stage 1:** `chain.invoke(...)` sends the request. Building `chain` with `|` only
  joins the steps. Without `StrOutputParser()` you get an `AIMessage`; its text is
  in `.content`.
- **Stage 2:** Only the `llm = ...` lines change. `invoke` takes a dict so every
  placeholder is filled by name, with no guessing.
- **Stage 3:** With the key `"name"`, the dict would produce `{"name": ...}`, and
  the catchphrase prompt would fail because `{company_name}` is missing. Python
  joins neighbouring string literals with nothing between them.
- **Stage 4:** `.partial()` fills in the subject list once, so every call only needs
  the question. Jinja treats single braces as plain text; it needs `{{input}}`.
- **Stage 5:** Classify, then route. An unknown label falls through to the `else`
  chain (maths, in the exercise).
- **Stage 6:** `chains["history"]` raises a `KeyError`, because there is no such
  key. `in` still matches a reply with extra words or punctuation, such as
  `"Biology."`. The `"physics"` default runs only when both the classifier and the
  fallback give no recognisable subject.
- **File 05 review questions:**
  1. No. Every string that contains `"mathematics"` also contains `"math"`, so the
     `"mathematics"` check adds nothing. Line 96 is different: `"biological"` does
     **not** contain `"biology"` (one ends in `-ical`, the other in `-y`), so that
     check does catch replies the first one misses. Test it in Python:
     `"biology" in "biological"` is `False`.
  2. `"biophysics"` contains `"physics"`, so it goes to physics, because that check
     runs first. `"mathematical biology"` contains both `"math"` and `"biology"`;
     math is checked before biology, so it goes to math. With `in`, the order of
     the checks decides ties.
  3. A wrong answer can come from two places: the router picked the wrong subject,
     or the right chain gave a poor answer. Printing the decision tells you which
     step to fix.

</details>

## Reference

| Code | What it does | Calls the model? |
| --- | --- | --- |
| `chain = prompt \| llm \| StrOutputParser()` | joins steps | No |
| `prompt.invoke({...}).to_string()` | shows the prompt the model would receive | No |
| `chain.invoke({...})` | runs every step | Yes |
| `(prompt \| llm).invoke({...})` | returns an `AIMessage`; text in `.content` | Yes |
| `{"key": chain_a} \| chain_b` | runs `chain_a`, passes its answer to `chain_b` as `{key}` | Yes, both |
| `prompt.partial(name=value)` | fills one placeholder in advance | No |
| `answer.strip().lower()` | cleans a model's one-word answer before comparing | No |
| `PromptTemplate(template=..., input_variables=[...], partial_variables={...})` | fills some placeholders in advance, without Jinja | No |
| `chains[subject].invoke({...})` | picks a chain from a dict by its name | Yes |

Common issues:

- `os.getenv()` returns `None`: `load_dotenv()` wasn't called, or the `.env` name is
  different.
- `ModuleNotFoundError` for `LLMChain` or `langchain.chains`: old video code; use pipes.
- The output includes chatty extras ("If you want, I can also…"): say exactly what
  to return, e.g. "Return only the name."
- A Jinja template shows `{input}` literally: use `{{input}}`.
