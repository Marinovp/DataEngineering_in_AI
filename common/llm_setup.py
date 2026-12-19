import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


def get_llm():
    load_dotenv()
    return ChatOpenAI(
        model=os.getenv("AZURE_DEPLOYMENT_NAME"),
        base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    )
