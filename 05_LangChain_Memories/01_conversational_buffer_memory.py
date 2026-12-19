import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("AZURE_DEPLOYMENT_NAME"),
    base_url=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
)

agent = create_agent(
    model=llm,
    checkpointer=InMemorySaver(),
    system_prompt="You are a friendly, talkative assistant. "
    "Give detailed replies of 3 to 4 sentences, use the user's name, and "
    "end with a follow-up question.",
)
config = {"configurable": {"thread_id": "demo"}}

print("First Response")
response1 = agent.invoke({"messages": "Hi, Im Marino"}, config=config)
print(response1["messages"][-1].content)

print("\nSecond Response")
response2 = agent.invoke({"messages": "What is my name?"}, config=config)
print(response2["messages"][-1].content)

print("\nThird Response")
response2 = agent.invoke({"messages": "What is my profession?"}, config=config)
print(response2["messages"][-1].content)

print("\n" + "=" * 50)
print("What is stored in memory")
for message in response2["messages"]:
    print(f"{message.type}: {message.content}")
