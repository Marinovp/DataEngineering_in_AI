"""Practice for the LLMChains source files.

From the chapter folder, run: python lessons/practice.py
Follow README.md: Exercises 1 -> 10, then the optional API bonus.
Replace each TODO print with your code. Checks for each exercise are in README.md.

No API calls: FakeListChatModel is a pretend model that replies with the text
you give it in `responses`. It lets you practise chain wiring offline and for free.
Solutions: solutions.py (open only after trying).
"""

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate


def header(title):
    print(f"\n{'=' * 10} {title} {'=' * 10}")


# ---------------------------------------------------------------------------
# Exercise 1: your first chain (source: 01_Local_Simple_LLMChain.py)
# Template: "What is a good name for a bakery that sells {food}?"
# 1. Print what the model would receive: prompt.invoke({...}).to_string()
# 2. Build chain = prompt | llm | StrOutputParser() and invoke it with food="sourdough".
# Name the result `result`. Expected: Crumb & Co
# ---------------------------------------------------------------------------
header("Exercise 1")
llm = FakeListChatModel(responses=["Crumb & Co"])
print("TODO: Exercise 1: build and invoke your first chain.")

prompt = PromptTemplate.from_template(
    "What is a good name for a bakery that sells {food}?"
)

chain = prompt | llm | StrOutputParser()

print(prompt.invoke({"food": "sourdough"}).to_string())

result = chain.invoke({"food": "sourdough"})
print(result)

assert result == "Crumb & Co"

# # ---------------------------------------------------------------------------
# # Exercise 2: with and without the parser
# # Build `no_parser = prompt | llm` (no StrOutputParser) and invoke it.
# # Print type(message).__name__ and then message.content.
# # Expected: AIMessage, then Crumb & Co
# # ---------------------------------------------------------------------------
header("Exercise 2")
llm = FakeListChatModel(responses=["Crumb & Co"])
print("TODO: Exercise 2: compare the result with and without the parser.")

no_parser = prompt | llm
message = no_parser.invoke({"food": "sourdough"})
print(type(message).__name__)  # AIMessage
print(message.content)  # Crumb & Co

assert type(message).__name__ == "AIMessage"
assert message.content == "Crumb & Co"

# ---------------------------------------------------------------------------
# Exercise 3: migrate old code (source: 01_Azure_Simple_LLMChain.py)
# This is the old LangChain style from the video. It no longer works:
#
#   prompt = PromptTemplate.from_template(
#       "Suggest 2 {style} names for a company that makes {product}."
#   )
#   chain = LLMChain(llm=llm, prompt=prompt)
#   result = chain.run(style="antique", product="colourful socks")
#
# Rewrite it the modern way. Name the result `result`.
# Hint: replace LLMChain with pipes, and .run() with .invoke({...}).
# ---------------------------------------------------------------------------
header("Exercise 3")
llm = FakeListChatModel(responses=["1. Old Thread Co\n2. Heritage Hosiery"])
print("TODO: Exercise 3: rewrite the old LLMChain code.")

prompt = PromptTemplate.from_template(
    "Suggest 2 {style} names for a company that makes {product}."
)

chain = prompt | llm | StrOutputParser()

result = chain.invoke({"style": "antique", "product": "colourful socks"})
print(result)

assert "Heritage Hosiery" in result


# ---------------------------------------------------------------------------
# Exercise 4: fix the bug (seen in 02_Simple_Sequential_Chain.py)
# Run this and look closely at the printed text. Something is missing. Why?
# Build a fixed template called `fixed`.
# ---------------------------------------------------------------------------
header("Exercise 4")
buggy = PromptTemplate.from_template(
    "What is a good name for a company that makes {product}? " "Return only the name."
)

print(buggy.format(product="tea"))
print("TODO: Exercise 4: build `fixed`.")

header("Exercise 4")
fixed = PromptTemplate.from_template(
    "What is a good name for a company that makes {product}? " "Return only the name."
)
text = fixed.format(product="tea")
print(text)


# ---------------------------------------------------------------------------
# Exercise 5: sequential chain (source: 02_Simple_Sequential_Chain.py)
# name_chain: "Name a company that makes {product}. Return only the name."
# catchphrase_chain: "Write a catchphrase for {company_name}. Return only the catchphrase."
# Join them so the name from chain 1 fills {company_name} in chain 2.
# Invoke with product="water bottles". Name the result `result`.
# Use these two pretend models, one per chain:
# ---------------------------------------------------------------------------
header("Exercise 5")
name_llm = FakeListChatModel(responses=["PureSip"])
catchphrase_llm = FakeListChatModel(responses=["Taste the purity in every sip."])
print("TODO: Exercise 5: build and join the two chains.")

name_chain = (
    PromptTemplate.from_template(
        "Name a company that makes {product}. Return only the name."
    )
    | name_llm
    | StrOutputParser()
)
catchphrase_chain = (
    PromptTemplate.from_template(
        "Write a catchphrase for {company_name}. Return only the catchphrase."
    )
    | catchphrase_llm
    | StrOutputParser()
)

overall_chain = {"company_name": name_chain} | catchphrase_chain
result = overall_chain.invoke({"product": "water bottles"})
print(result)
assert result == "Taste the purity in every sip."

# ---------------------------------------------------------------------------
# Exercise 6: fix the router prompt (source: 03_Simple_Router_Chain.py)
# Run this: the question never appears in the prompt. Why?
# Fix the template and name it `router_prompt` (keep the .partial(...)).
# ---------------------------------------------------------------------------
header("Exercise 6")
subjects = [("physics", "questions about physics"), ("maths", "questions about maths")]
buggy_router = PromptTemplate.from_template(
    "Choose the best subject. Options:\n"
    "{% for s in subjects %}- {{s[0]}}: {{s[1]}}\n{% endfor %}"
    "Return only the subject name.\n"
    "question: {input}",
    template_format="jinja2",
).partial(subjects=subjects)
print(buggy_router.invoke({"input": "What is 5 x 9?"}).to_string())
print("TODO: Exercise 6: build `router_prompt`.")


header("Exercise 6 - Fixed")
subjects = [("physics", "questions about physics"), ("maths", "questions about maths")]
router_prompt = PromptTemplate.from_template(
    "Choose the best subject. Options:\n"
    "{% for s in subjects %}- {{s[0]}}: {{s[1]}}\n{% endfor %}"
    "Return only the subject name.\n"
    "question: {{input}}",
    template_format="jinja2",
).partial(subjects=subjects)
print(router_prompt.invoke({"input": "What is 5 x 9?"}).to_string())

print("TODO: Exercise 6: build `router_prompt`.")

# ---------------------------------------------------------------------------
# Exercise 7: route the question (the step 04_Complex_Simple_Router_Chain.py still needs)
# 1. classifier_chain = router_prompt | classifier_llm | StrOutputParser()
# 2. physics_chain and maths_chain: "You are a physics/maths teacher. Answer: {input}"
# 3. Write def route(question): classify it, then use if/else to run the right chain.
# Note that the classifier replies "Maths\n", not "maths". Clean it before comparing.
# Expected: route("What is 5 x 9?") returns "45"
# ---------------------------------------------------------------------------
header("Exercise 7")
classifier_llm = FakeListChatModel(responses=["Maths\n"])
physics_llm = FakeListChatModel(responses=["Physics answer"])
maths_llm = FakeListChatModel(responses=["45"])
print("TODO: Exercise 7: classify, then route.")

classifier_chain = router_prompt | classifier_llm | StrOutputParser()

physics_chain = (
    PromptTemplate.from_template("You are a physics teacher. Answer: {input}")
    | physics_llm
    | StrOutputParser()
)
maths_chain = (
    PromptTemplate.from_template("You are a maths teacher. Answer: {input}")
    | maths_llm
    | StrOutputParser()
)


def route(question):
    subject = classifier_chain.invoke({"input": question}).strip().lower()
    print(f"router decided: {subject}")
    if subject == "physics":
        return physics_chain.invoke({"input": question})
    return maths_chain.invoke({"input": question})


answer = route("What is 5 x 9?")
print(answer)
assert answer == "45"


# # ---------------------------------------------------------------------------
# # Exercise 8: router prompt without Jinja (source: 05_complex_routing_chain.py)
# # Build `subject_prompt` with PromptTemplate(template=..., input_variables=[...],
# # partial_variables={...}) so the three descriptions are filled in advance.
# # Only {input} should be left for invoke.
# # ---------------------------------------------------------------------------
header("Exercise 8")
descriptions = {
    "physics": "motion, forces, energy",
    "math": "algebra, geometry, statistics",
    "biology": "cells, plants, genetics",
}
subject_template = (
    "Choose the single best subject.\n"
    "- physics: {physics_desc}\n"
    "- math: {math_desc}\n"
    "- biology: {biology_desc}\n"
    "Return only the subject name.\n"
    "Question: {input}"
)
print("TODO: Exercise 8: build `subject_prompt`.")


# # ---------------------------------------------------------------------------
# # Exercise 9: a dict of chains instead of if/else (source: 05_complex_routing_chain.py)
# # 1. classifier_chain = subject_prompt | classifier_llm | StrOutputParser()
# # 2. One chain per subject: "You are a <subject> expert. Answer: {input}"
# # 3. Put them in a dict called `chains` with the keys "physics", "math", "biology".
# # 4. Write def route(question): clean the classifier's reply, then run chains[subject].
# # Expected: route("What do mitochondria do?") returns "They make energy for the cell."
# # ---------------------------------------------------------------------------
# header("Exercise 9")
# classifier_llm = FakeListChatModel(responses=["Biology\n"])
# physics_llm = FakeListChatModel(responses=["Physics answer"])
# math_llm = FakeListChatModel(responses=["Math answer"])
# biology_llm = FakeListChatModel(responses=["They make energy for the cell."])
# print("TODO: Exercise 9: build `chains` and `route`.")


# # ---------------------------------------------------------------------------
# # Exercise 10: a fallback router (source: smart_router in 05_complex_routing_chain.py)
# # This classifier chats instead of giving one word, so chains[...] would fail.
# # 1. Write def match_subject(reply): return "physics", "math" or "biology" if that
# #    word is IN the lower-cased reply, otherwise None.
# # 2. fallback_chain: "Return ONLY one word: physics, math or biology. Question: {input}"
# # 3. Write def smart_route(question):
# #    - try the classifier; if match_subject gives None, try the fallback chain;
# #    - if that is None too, use "physics";
# #    - run the matching chain from Exercise 9's `chains`.
# # Expected: smart_route("What do mitochondria do?") returns "They make energy for the cell."
# # ---------------------------------------------------------------------------
# header("Exercise 10")
# chatty_llm = FakeListChatModel(responses=["Hmm, maybe chemistry?"])
# fallback_llm = FakeListChatModel(responses=["Biology."])
# print("TODO: Exercise 10: build `match_subject`, `fallback_chain` and `smart_route`.")


# # ---------------------------------------------------------------------------
# # Bonus: OPTIONAL: call your real Azure model (uses API credit)
# # Swap a FakeListChatModel for the real llm below and run one of your chains.
# # The answer will vary from run to run, so the README checks won't match.
# # ---------------------------------------------------------------------------
# # import os
# # from dotenv import load_dotenv
# # from langchain_openai import ChatOpenAI
# # load_dotenv()
# # llm = ChatOpenAI(
# #     model=os.getenv("AZURE_DEPLOYMENT_NAME"),
# #     base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
# #     api_key=os.getenv("AZURE_OPENAI_API_KEY"),
# # )
# # TODO
