import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain.memory import ConversationSummaryMemory
from langchain.chains import ConversationChain

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("AZURE_DEPLOYMENT_NAME"),
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
)


memory_summary = ConversationSummaryMemory(llm=llm)
conversation = ConversationChain(llm=llm, memory=memory_summary, verbose=True)

conversation.predict(
    input="i love learning new coding languages at Data Engineering Academy"
)
conversation.predict(
    input="I am currently learning Langchain because i am intrested in Generative AI"
)
conversation.predict(
    input="I will be earger to learn Langgraph and create Agents after i complete learning langchain"
)


print("\n" + "=" * 50)
print("what is stored in memory?")
# print(memory_summary.buffer)
print(memory_summary.load_memory_variables({}))
