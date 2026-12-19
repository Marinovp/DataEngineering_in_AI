import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# from langchain_core.memory import ConversationBufferMemory
# from langchain_core.chain import ConversationChain

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("AZURE_DEPLOYMENT_NAME"),
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
)

memory = RunnableWithMessageHistory()
conversation = InMemoryChatMessageHistory(llm=llm, memory=memory, verbose=True)

print("First Response")
response1 = conversation.predict(input="Hi, Im Marino")
print(response1)

print("\nSecond Response")
response2 = conversation.predict(input="What is my name?")
print(response2)


print("\n" + "=" * 50)
print("What is stored in memory")
print(memory.buffer)
print(memory.load_memory_variables({}))
