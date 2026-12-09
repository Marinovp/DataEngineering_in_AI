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

## Chain 1
name_chain = (
    PromptTemplate.from_template(
        "What is a good name for a company that makes {product}? "
        "Return only the name"
    )
    | llm
    | StrOutputParser()
)

## Chain 2
catchphrase_chain = (
    PromptTemplate.from_template(
        "Write a creative 10 word catchphrase for the company {company_name}"
    )
    | llm
    | StrOutputParser()
)

# Combine the two chains into a single sequential chain
overall_chain = {"company_name": name_chain} | catchphrase_chain

final_result = overall_chain.invoke({"product": "eco-friendly water bottles"})
print(final_result)
