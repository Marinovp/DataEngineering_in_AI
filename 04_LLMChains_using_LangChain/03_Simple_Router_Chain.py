import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("AZURE_DEPLOYMENT_NAME"),
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
)

destination = [
    ("physics", "For questions about physics"),
    ("maths", "For questions about math"),
    ("biology", "For questions about biology"),
]

router_template = """
    You are an expert at categorizing questions.
    Choose the best subject for the user question. Your options are :
    {% for subject in subjects %}
    - {{subject[0]}}:{{subject[1]}}
    {% endfor %}

    Return only the name of the subject, nothing else:

    question: {{input}}
"""

router_prompt = PromptTemplate.from_template(router_template, template_format="jinja2")
router_prompt = router_prompt.partial(subjects=destination)

router_chain = router_prompt | llm | StrOutputParser()


# print("Simulation RouterChain Decision")
user_question = "What is a five x nine"
print(f"question: {user_question}")
decision = router_chain.invoke({"input": user_question})
print(f"router decide: {decision}")
