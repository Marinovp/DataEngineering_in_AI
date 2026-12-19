import os
from langchain.agents import create_agent
from langchain.memory import ConversationBufferWindowMemory
from langchain.chain import ConversationChain
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import SummarizationMiddleware

from common.llm_setup import get_llm

llm = get_llm()

# k=2 this is how many conversation will remember
window_memory = ConversationBufferWindowMemory(k=2, return_message=True)

print("First Message")
response1 = conversation.predict(input="Hi, Im Marino and Im a Data Engineer")
print(response1)


print("Second Message")
response2 = conversation.predict(input="I work at google")
print(response2)

print("Third Message")
response3 = conversation.predict(input="I specialize in GenAI using langchain")
print(response3)

print("\n" + "=" * 60)
print(window_memory.load_memory_variables())
