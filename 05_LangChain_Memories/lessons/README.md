# Learning path: memory with LangChain (files 01–03, plus entity memory)

This guide reviews what the source files in this chapter do, explains how they
connect, and gives you a practice order. Chapter 04 taught you how to *ask* a model
something. This chapter is about making it *remember* what was said before.

There are two sets of exercises:

- `practice.py` runs offline and free. The answers never change, so you can check them.
- `live_practice.py` uses your real Azure model. It shows what memory costs and where
  it goes wrong. Each run uses a little API credit.

## Before you begin

You should be comfortable with chapter 04: `prompt | llm | StrOutputParser()` and
`invoke`.

**The one idea to keep in mind: the model remembers nothing.** Every call starts from
zero. "Memory" means your code sends earlier information again with each new question.
The four memory types differ only in *what they send*:

```text
Conversation so far:  [1] [2] [3] [4] [5] [6]  + new question

Buffer    sends  [1] [2] [3] [4] [5] [6]  + question     everything
Window    sends                  [5] [6]  + question     only the last k exchanges
Summary   sends  (summary of 1-4) [5] [6] + question     old messages, shortened
Entity    sends  {Marino: ..., Google: ...} + question   a notebook of facts
```

New terms in this chapter:

- **Agent:** a model wrapped by `create_agent`, which can have memory added to it.
- **Checkpointer (`InMemorySaver`):** saves the conversation after each call. It lives
  in RAM, so it's empty again when the script ends.
- **`thread_id`:** the name of a conversation. Same name, same history.
- **Exchange:** one message from you plus one reply, so 2 messages.
- **Middleware:** your code that runs around the model call and can change what is sent.
- **Entity:** a person, company or tool worth remembering facts about.
- **`NameBot`:** a pretend model for the exercises. It knows your name only if it can
  see "Marino" in the messages it was sent.

## Old LangChain vs. new LangChain

The video's memory classes were removed in LangChain 1.0. Here is the translation:

| Video (old) | What you use now (LangChain 1.x) |
| --- | --- |
| `ConversationChain(llm=llm, memory=...)` | `create_agent(model=llm, checkpointer=InMemorySaver())` |
| `ConversationBufferMemory()` | `InMemorySaver()` plus a `thread_id` |
| `ConversationSummaryMemory(llm=llm)` | `SummarizationMiddleware(model=llm, ...)` |
| `ConversationBufferWindowMemory(k=2)` | your own function with `@wrap_model_call` |
| `ConversationEntityMemory(llm=llm)` | your own dict plus `@dynamic_prompt` |
| `conversation.predict(input="...")` | `agent.invoke({"messages": "..."}, config=config)` |
| `memory.load_memory_variables({})` | `agent.get_state(config).values["messages"]` |

## Summary of the source files

| File | What the code does | What to remember |
| --- | --- | --- |
| [01_conversational_buffer_memory.py](../01_conversational_buffer_memory.py) | Tells the agent your name, then asks for your name and your profession. | It can repeat only what you told it. You never gave your profession. |
| [02_conversational_summary_memory.py](../02_conversational_summary_memory.py) | Sends three messages. Before the third reply, the older ones become a summary. | The summary **replaces** the old messages in the saved history. |
| [03_conversational_buffer_window_memory.py](../03_conversational_buffer_window_memory.py) | Sends only the last `k` exchanges to the model. | The full history stays saved. The window only limits what is **sent**. |
| `04_entity_memory.py` | You will write this one yourself in Stage 5. | Facts live outside the conversation. |

Small things to improve as you review:

- **01, line 33:** the third reply is stored in `response2` again. `response3` is clearer.
- **01 and 02:** both still have the copied `ChatOpenAI(...)` block. Use `get_llm()`.
- **03, lines 10–11:** the comment says `k=2` but the code says `k = 5`. With only four
  messages, `k = 5` never drops anything.

## Setup and how to use this guide

From the repository root:

```bash
source langchains/bin/activate
cd 05_LangChain_Memories
```

Practice and solutions:

```bash
python lessons/practice.py
python lessons/solutions.py
python lessons/live_practice.py     # uses API credit
python lessons/live_solutions.py    # uses API credit
```

Work on one exercise at a time. Many say **GUESS FIRST**: write your guess down before
you run the code. Being wrong and finding out why is what makes it stick.

Replace each `TODO` print with your code, then paste the check from this guide below
it. `assert` means "stop with an error if this is false", so no output means it passed.

## Stage 1: The model forgets (file 01)

**Goal:** prove that the model has no memory, then give it some.

Read [01_conversational_buffer_memory.py](../01_conversational_buffer_memory.py). Two
pieces work together:

```python
agent = create_agent(model=llm, checkpointer=InMemorySaver())   # where to save
config = {"configurable": {"thread_id": "demo"}}                # which conversation
```

What happens on each `agent.invoke(..., config=config)`:

```text
load the history of "demo" -> add your message -> model reads it all -> save everything
```

**Practice:** Exercises 1, 2 and 3. Checks:

```python
# Exercise 1
assert answer == "I don't know your name."

# Exercise 2
assert answer == "Your name is Marino."
assert len(response["messages"]) == 4

# Exercise 3
assert same_chat == "Your name is Marino."
assert new_chat == "I don't know your name."
```

**Before moving on, explain without looking:** What does the checkpointer do? What does
the `thread_id` do? Why are there 4 messages in Exercise 2 when you sent only 2?

## Stage 2: From `predict` to your own function (file 01)

**Goal:** translate the video's code, and avoid the most common memory bug.

There's no `predict` any more, but you can write your own:

```python
def ask(agent, text, thread_id="demo"):
    config = {"configurable": {"thread_id": thread_id}}
    response = agent.invoke({"messages": text}, config=config)
    return response["messages"][-1].content
```

`response["messages"]` is the whole conversation, `[-1]` is the last message (the
reply), and `.content` is its text.

**Practice:** Exercise 4, then the bug in Exercise 5. Check for both:

```python
assert answer == "Your name is Marino."
```

**Before moving on, explain without looking:** Why did `buggy_ask` forget, even though
it had a checkpointer and the same `thread_id` each time?

**Try it live:** Live 1. Watch the token count on every line.

## Stage 3: Window memory (file 03)

**Goal:** limit what is sent, and work out what gets forgotten.

Read [03_conversational_buffer_window_memory.py](../03_conversational_buffer_window_memory.py).
Buffer memory resends everything, so each call costs more than the last. A window sends
only the most recent part:

```python
@wrap_model_call                                           # run me around each model call
def window_memory(request, handler):
    last_messages = request.messages[-(2 * k + 1):]        # keep the last few
    return handler(request.override(messages=last_messages))   # call the model with them
```

Why `2 * k + 1`? Each exchange is 2 messages, plus 1 for your new question:

| `k` | Messages sent | What they are |
| --- | --- | --- |
| 1 | 3 | 1 exchange + the question |
| 2 | 5 | 2 exchanges + the question |
| 3 | 7 | 3 exchanges + the question |

**Practice:** Exercises 6 and 7. Checks:

```python
# Exercise 6
assert answer == "I don't know your name."
assert sent == [1, 3, 3]

# Exercise 7
assert answer == "Your name is Marino."
assert k == 3
```

**Before moving on, explain without looking:** Why does `sent` start with 1 and not 3?
After a message falls out of the window, is it deleted?

**Try it live:** Live 2. Compare the tokens with Live 1.

## Stage 4: Summary memory (file 02)

**Goal:** explain when a summary is made, and what it can lose.

Read [02_conversational_summary_memory.py](../02_conversational_summary_memory.py):

```python
summary = SummarizationMiddleware(
    model=llm,                    # the model that writes the summary
    trigger=("messages", 4),      # summarise when there are 4 messages or more
    keep=("messages", 2),         # leave the newest 2 as they are
)
```

Follow the third message in Exercise 8:

```text
before:  [Hi, I'm Marino] [OK.] [I work at Google] [OK.] [What is my name?]   5 messages
          └────────── summarised ──────────────┘   └─────── kept ────────┘
after:   [summary] [OK.] [What is my name?]                                   3 messages
```

The model then replies, so 4 messages are saved at the end.

**Practice:** Exercise 8. Check:

```python
assert answer == "Your name is Marino."
assert "The user is Marino." in messages[0].content
assert len(messages) == 4
```

**Before moving on, explain without looking:** Step 5 changed the summary and the agent
forgot. Why couldn't it look at the original message? How is that different from a
window?

**Try it live:** Live 3. This one is worth running several times. When these lessons
were tested, the default summary dropped the lucky number in 2 of 3 runs. It also used
*more* tokens than buffer memory, because the chat was so short. Summaries pay off in
long conversations.

You can tell the model what to keep by adding `summary_prompt=fact_prompt` (the prompt
is in `live_practice.py`). With it, the number survived in 3 of 3 test runs.

## Stage 5: Entity memory (new)

**Goal:** remember facts instead of messages.

Think of a notebook with one entry per person, company or tool:

```python
entities = {
    "Marino": "a data engineer",
    "Google": "where Marino works",
}
```

It takes two steps, and you know the first one from chapter 04:

```text
1. SAVE   your message -> extract_chain -> "Marino: a data engineer" -> entities dict
2. USE    entities dict -> system prompt -> agent answers using the facts
```

Step 2 uses a new decorator. `@dynamic_prompt` builds a fresh system prompt before each
model call, so the agent always sees the latest notebook:

```python
@dynamic_prompt
def entity_prompt(request):
    return f"Facts you know: {entities}"
```

**Practice:** Exercises 9 and 10. Checks:

```python
# Exercise 9
assert entities == {"Marino": "a data engineer", "Google": "where Marino works"}

# Exercise 10
assert answer == "Your name is Marino."
```

**Before moving on, explain without looking:** Exercise 10 has no checkpointer and a
brand-new `thread_id`. Where did the name come from? If two people used this agent, what
would go wrong with a single `entities` dict?

**Try it live:** Live 4. Then write your own `04_entity_memory.py` in the chapter
folder: `save_entities`, `entity_prompt`, and a `predict(text)` function that saves the
facts first and then asks the agent. Send:

1. `"Hi, I'm Marino and I'm a Data Engineer"`
2. `"I work at Google"`
3. `"What is my name, and where do I work?"`

Finish by printing the notebook.

## Which memory should you use?

| Type | Good for | Watch out for |
| --- | --- | --- |
| Buffer | Short chats where every detail matters | Cost grows with every message |
| Window | Long chats where only recent messages matter | Forgets older facts completely |
| Summary | Long chats where the overall story matters | Can lose details; extra model calls |
| Entity | Facts about people or things, across many chats | Needs an extra model call per message; remembers facts, not the conversation |

**Practice without code.** Pick a memory type for each, and say why:

1. A support bot that answers one quick question and closes.
2. A personal assistant that should know your job next week.
3. A two-hour planning session where early decisions still matter.
4. A translation bot that only needs the last few sentences.

## Make it stick: short reviews over the next week

Try from memory first, then check the guide.

| When | What to do | How to check |
| --- | --- | --- |
| First session | Stages 1–2, Exercises 1–5 and Live 1. | Explain "the model remembers nothing" aloud. |
| Next day | Rebuild Exercise 2 without looking, then do Stage 3. | Write down what `k = 4` sends, then test it. |
| Following session | Stage 4, including step 5 of Exercise 8. | Draw the before/after diagram from memory. |
| Two days later | Stage 5 and Live 4. Write `04_entity_memory.py`. | It answers both parts of the third question. |
| Three days later | Close everything and draw the four "sends" lines from the top of this guide. | Compare with "Before you begin". |
| One week later | Do the independent task below without copying. | Use its checklist. |

### Independent task: a pipeline support assistant

Build an assistant for data-pipeline problems with your real `llm`. Use **two** memory
types together: a window for the chat, and a notebook for the facts.

1. `save_entities(text)` collects facts about pipelines, tables and tools. Change the
   extract prompt to ask for those instead of people and companies.
2. `entity_prompt` puts those facts in the system prompt.
3. `window_memory` uses `k = 1`.
4. The agent uses `middleware=[entity_prompt, window_memory]` and a checkpointer.

Send these one at a time:

- `"The orders_daily pipeline runs in Airflow and loads into Snowflake."`
- `"What does a retry do?"`
- `"What is a good name for a test table?"`
- `"Which tool runs orders_daily?"`

You are done when:

- The last answer is Airflow, even though that message fell out of the window.
- You can say which memory type supplied that answer.
- With `entity_prompt` removed from the list, it no longer knows. (It may still *guess*
  Airflow, because that's a popular tool. Look for "I'm not sure" or a list of options.)

## Quick self-check answers: open after attempting the questions

<details>
<summary>Compare your explanations</summary>

- **Stage 1:** The checkpointer saves and loads the history. The `thread_id` says which
  history. There are 4 messages because each of your 2 messages got a reply.
- **Stage 2:** `buggy_ask` built a new `InMemorySaver` on every call, so each call
  started with empty storage. Build the agent once, outside the function.
- **Stage 3:** On the first call only 1 message exists, so only 1 can be sent. Nothing
  is deleted: the checkpointer still has the full history.
- **Stage 4:** The summary replaced the original messages in the saved history, so there
  was nothing left to look at. A window only hides old messages from the model.
- **Stage 5:** The name came from the system prompt, which was built from `entities`.
  With a single dict, two users would see and overwrite each other's facts. You would
  need one notebook per user.
- **Which memory:** 1. Buffer: the chat is short. 2. Entity: the facts must outlive the
  conversation, and the dict would have to be saved to a file or database to last until
  next week. 3. Summary: early decisions matter, but the chat is long. 4. Window: only
  recent text matters.
- **Live 1 and 2:** Buffer tokens grow on every line. Window tokens level off, but the
  lucky number is forgotten.

</details>

## Reference

| Code | What it does | Calls the model? |
| --- | --- | --- |
| `create_agent(model=llm, checkpointer=InMemorySaver())` | builds an agent with buffer memory | No |
| `agent.invoke({"messages": "..."}, config=config)` | sends a message and saves the result | Yes |
| `response["messages"][-1].content` | the text of the reply | No |
| `response["messages"][-1].usage_metadata["input_tokens"]` | how many tokens were sent (real model only) | No |
| `agent.get_state(config).values["messages"]` | the saved history | No |
| `@wrap_model_call` | changes what is sent to the model | No |
| `@dynamic_prompt` | builds the system prompt before each call | No |
| `SummarizationMiddleware(...)` | replaces old messages with a summary | Yes, when triggered |

Common issues:

- `No module named 'common'`: `PYTHONPATH` isn't set. Run `source ~/.zshrc`.
- `No module named 'langchain.memory'`: old video code. Use the translation table.
- An error about a missing `thread_id`: you have a checkpointer but didn't pass `config`.
- `'function' has no attribute 'wrap_tool_call'`: a function in `middleware=[...]` is
  missing its decorator.
- The agent forgets everything between runs: expected. `InMemorySaver` is cleared when
  the script ends.
