"""
This version was the original version of the code from the DEA Video.

Part of the code does not work because langchain library
has been updated and some of the classes have been deprecated.
Will keep as it for reference.
"""

import os
from dotenv import load_dotenv
from openai import OpenAI
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables from .env file

load_dotenv()

## For debugging, you can print the environment variables to ensure they are loaded correctly
# api_key=os.getenv("AZURE_OPENAI_API_KEY")
# if not api_key:
#     raise RuntimeError("AZURE_OPENAI_API_KEY is not set (check your .env)")
# print(f"API key loaded ({len(api_key)} chars)")


llm = ChatOpenAI(
    model=os.getenv("AZURE_DEPLOYMENT_NAME"),
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
)

prompt = PromptTemplate.from_template(
    "Suggest 5 {style} names for a company that makes {product}?"
)

chain = prompt | llm | StrOutputParser()

result = chain.invoke({"product": "colourful socks", "style": "antique"})
print(result)
