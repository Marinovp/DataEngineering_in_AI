"""Solutions for practice.py: try the exercises yourself first!

From the chapter folder: python lessons/solutions.py
No API calls run by default. FakeListChatModel is a pretend model that replies
with the text you give it, so the chains run offline, free, and the same every time.
"""

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate


def header(title):
    print(f"\n{'=' * 10} {title} {'=' * 10}")


# Exercise 1: your first chain
# prompt fills the template, llm answers, StrOutputParser turns the answer into a str.
header("Exercise 1")
llm = FakeListChatModel(responses=["Crumb & Co"])
prompt = PromptTemplate.from_template("What is a good name for a bakery that sells {food}?")

print(prompt.invoke({"food": "sourdough"}).to_string())  # what the model receives

chain = prompt | llm | StrOutputParser()
result = chain.invoke({"food": "sourdough"})
print(result)
assert result == "Crumb & Co"

# Exercise 2: with and without the parser
# Without the parser you get the whole AIMessage; .content holds the text.
header("Exercise 2")
llm = FakeListChatModel(responses=["Crumb & Co"])
no_parser = prompt | llm
message = no_parser.invoke({"food": "sourdough"})
print(type(message).__name__)  # AIMessage
print(message.content)  # Crumb & Co

# Exercise 3: migrate the old LLMChain code
# LLMChain(llm, prompt)  ->  prompt | llm | StrOutputParser()
# chain.run(...)         ->  chain.invoke({...}) with one key per placeholder
header("Exercise 3")
llm = FakeListChatModel(responses=["1. Old Thread Co\n2. Heritage Hosiery"])
prompt = PromptTemplate.from_template("Suggest 2 {style} names for a company that makes {product}.")
chain = prompt | llm | StrOutputParser()
result = chain.invoke({"style": "antique", "product": "colourful socks"})
print(result)
assert "Heritage Hosiery" in result

# Exercise 4: fix the missing space
# Python glues neighbouring strings together with nothing in between.
header("Exercise 4")
fixed = PromptTemplate.from_template(
    "What is a good name for a company that makes {product}? " "Return only the name."
)
text = fixed.format(product="tea")
print(text)
assert text == "What is a good name for a company that makes tea? Return only the name."

# Exercise 5: sequential chain
# The dict runs name_chain and puts its answer under the key "company_name",
# which is exactly what the catchphrase prompt needs.
header("Exercise 5")
name_chain = (
    PromptTemplate.from_template("Name a company that makes {product}. Return only the name.")
    | FakeListChatModel(responses=["PureSip"])
    | StrOutputParser()
)
catchphrase_chain = (
    PromptTemplate.from_template("Write a catchphrase for {company_name}. Return only the catchphrase.")
    | FakeListChatModel(responses=["Taste the purity in every sip."])
    | StrOutputParser()
)
overall_chain = {"company_name": name_chain} | catchphrase_chain
result = overall_chain.invoke({"product": "water bottles"})
print(result)
assert result == "Taste the purity in every sip."

# Exercise 6: fix the router prompt
# In a jinja2 template a variable needs double braces: {{input}}, not {input}.
header("Exercise 6")
subjects = [("physics", "questions about physics"), ("maths", "questions about maths")]
router_prompt = PromptTemplate.from_template(
    "Choose the best subject. Options:\n"
    "{% for s in subjects %}- {{s[0]}}: {{s[1]}}\n{% endfor %}"
    "Return only the subject name.\n"
    "question: {{input}}",
    template_format="jinja2",
).partial(subjects=subjects)
text = router_prompt.invoke({"input": "What is 5 x 9?"}).to_string()
print(text)
assert "question: What is 5 x 9?" in text
assert "- maths: questions about maths" in text

# Exercise 7: route the question
# Step 1: the classifier chain picks a subject. Step 2: an ordinary if picks the chain.
# .strip().lower() turns "Maths\n" into "maths" so the comparison matches.
header("Exercise 7")
classifier_chain = router_prompt | FakeListChatModel(responses=["Maths\n"]) | StrOutputParser()

physics_chain = (
    PromptTemplate.from_template("You are a physics teacher. Answer: {input}")
    | FakeListChatModel(responses=["Physics answer"])
    | StrOutputParser()
)
maths_chain = (
    PromptTemplate.from_template("You are a maths teacher. Answer: {input}")
    | FakeListChatModel(responses=["45"])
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

# Bonus (uncomment to call your Azure model; uses API credit)
# import os
# from dotenv import load_dotenv
# from langchain_openai import ChatOpenAI
# load_dotenv()
# llm = ChatOpenAI(
#     model=os.getenv("AZURE_DEPLOYMENT_NAME"),
#     base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
#     api_key=os.getenv("AZURE_OPENAI_API_KEY"),
# )
# chain = PromptTemplate.from_template("Name a bakery that sells {food}.") | llm | StrOutputParser()
# print(chain.invoke({"food": "sourdough"}))
